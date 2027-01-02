//! Daemon-RAM caches for post-Phase-O whole-program B1 analyses and incremental reuse.
//!
//! Provides two 100% fail-closed caching mechanisms sharing one byte-bounded [`PostOB1MemCache`]:
//! - **Whole-program snapshot caches** keyed by environment digest + per-function exact digests
//!   (and, for read-only non-React B1 analyses, lazy literal-blind structural equivalence verification
//!   on `1..=32` changed functions).
//! - **Per-function incremental scan and decision caches** keyed by `(fn_digest, env_digest)` (and
//!   validated against any consulted callee digests) so structural edits only re-scan the few
//!   changed functions while unchanged functions reuse cached local facts in microseconds.

#![deny(clippy::wildcard_enum_match_arm)]

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use mires_jir_ssa::repr::{
    AbiRewritten, BlockTarget, Carrier, CarrierPolicy, CellId, Func, Op, OpKind, PreAbi, Proj,
    RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_jsast::artifact::ReactArtifactReport;
use mires_marker_abi::host::HostIntrinsic;
use mires_object::item::{AllocShimBody, AllocatorProvider, Linkage, SynthesizedItem};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::interns::{BytesId, Interns, SigId, StrId};
use mires_object::jir::origin::{CallerLocation, OriginTable, SourceFactId};
use mires_object::jir::semantic::{
    AbiSignature, AssertMessage, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree,
    CoroutineDesugaring, CoroutineKind, CoroutineSource, DefinitionId, DropGlue, DropGlueLoop,
    GlobalReference, HostPayload, InlineHint, ItemId, Signature, SpreadArgument, StandardOperation,
    StaticStep, UnaryOp, VtableMethod,
};
use mires_object::jir::summary::{
    PhysicalSummary, SemanticKey, ThinFlags, ThinSummary, ThinSummaryKind,
};
use mires_object::jir::types::{
    AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey,
    FloatWidth, HeapAllocator, IntWidth, IteratorIdentity, JsFacts, JsShape, LayoutFacts,
    LayoutShape, Niche, NominalAbi, PinnedBoundary, PointerForm, SigAbi, SigDescriptor,
    SpecializedEnumRepr, StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor, TypeId,
    TypeKind, WellKnownAdt, WireEnumRepr,
};
use mires_object::object::{ItemKind, SectionId};

use crate::analysis::byte_views::{ByteViewHazard, ByteViewPlan, RawAllocFnSummary};
use crate::analysis::field_effects::{FieldEffects, FnEffectSummary, PerFuncImmutAudit};
use crate::analysis::heap::{BoxScanAcc, HeapAnalysis, RawAllocReach, TrackedSet, World2FuncFlags};
use crate::analysis::host_str_region::{FuncScan as HostStrFuncScan, HostStrRegion};
use crate::analysis::intrinsic::IntrinsicId;
use crate::analysis::str_provenance::{CachedPostOStrProv, FatStrRegion};
use crate::analysis::utf16_str::Utf16StrPlan;
use crate::daemon::record_daemon_profile_hit;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::jir::decline::Decline;
use crate::link::compile::fat_region::{
    ActiveFatRegion, ActiveHostRegionInstalled, InstalledStrRegion,
};
use crate::link::compile::fn_cache::hash_stmt_canonical;
use crate::link::partition::cache::exe_fingerprint;
use crate::lower::bstr::FatStrOptCtx;
use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::opt::memo_slots::call_host_intrinsic;
use crate::opt::react_memo::{LocalPurityInfo, ProgramReactFacts, UnboxScalarPhase1Plan};
use crate::opt::OptStats;
use crate::plan::abi_flat::{AbiPlan, FlatSig};
use crate::plan::flat_fields::{FlatFieldsPlan, LocalSsaAuditDelta};
use crate::plan::flat_i64_array::{FlatI64ArrayPlan, FuncAuditDelta as FlatI64FnAuditDelta};
use crate::plan::native_types::{NativeBody, ReprOutcome, TypeAudit as NativeTypesFnAudit};
use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatPlan};
use crate::plan::soa_vec::{SoaFuncAuditOutcome, SoaPlan};
use crate::ptr_key::InternsKey;

/// Maximum number of changed functions inspected by lazy literal-blind equivalence checking before
/// failing closed to a snapshot miss (and falling through to per-function incremental caches).
const MAX_EQUIV_DIFF_FUNCS: usize = 32;

const SNAPSHOT_HEAP_MAX_BYTES: usize = 48 * 1024 * 1024;
const SNAPSHOT_MEDIUM_MAX_BYTES: usize = 32 * 1024 * 1024;
const SNAPSHOT_SMALL_MAX_BYTES: usize = 16 * 1024 * 1024;
const FN_SCAN_LARGE_MAX_BYTES: usize = 32 * 1024 * 1024;
const FN_SCAN_MEDIUM_MAX_BYTES: usize = 24 * 1024 * 1024;
const FN_SCAN_SMALL_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of whole-program snapshots retained per `SnapshotCache` (latest edit;
/// literal-blind equivalence checks match against the immediately preceding build without keeping
/// duplicate multi-megabyte whole-program snapshots resident).
const MAX_SNAPSHOT_ENTRIES: usize = 1;

// -------------------------------------------------------------------------------------------
// Deterministic byte-bounded LRU caches (Hash128 identity-hashed O(1) lookup, BTreeMap order)
// -------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct BuildHash128Hasher;

#[derive(Default)]
struct Hash128IdentityHasher(u64);

impl Hasher for Hash128IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = self.0;
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            acc ^= u64::from_le_bytes(buf);
        }
        self.0 = acc;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 ^= i;
    }
}

impl BuildHasher for BuildHash128Hasher {
    type Hasher = Hash128IdentityHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        Hash128IdentityHasher(0)
    }
}

#[derive(Debug)]
struct LruEntry<V> {
    value: V,
    weight: usize,
    tick: u64,
}

#[derive(Debug)]
struct BoundedLru<K: Ord + std::hash::Hash + Clone, V> {
    max_bytes: usize,
    total_bytes: usize,
    clock: u64,
    map: HashMap<K, LruEntry<V>, BuildHash128Hasher>,
    order: BTreeMap<u64, K>,
}

impl<K: Ord + std::hash::Hash + Clone, V> BoundedLru<K, V> {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            clock: 0,
            map: HashMap::with_hasher(BuildHash128Hasher),
            order: BTreeMap::new(),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn get(&mut self, key: &K) -> Option<&V> {
        if self.total_bytes.saturating_mul(2) < self.max_bytes {
            return self.map.get(key).map(|entry| &entry.value);
        }
        let tick = self.next_tick();
        let entry = self.map.get_mut(key)?;
        let old_tick = entry.tick;
        entry.tick = tick;
        self.order.remove(&old_tick);
        self.order.insert(tick, key.clone());
        Some(&entry.value)
    }

    fn insert(&mut self, key: K, value: V, weight: usize) {
        let weight = weight.max(1);
        if weight > self.max_bytes {
            return;
        }
        if let Some(prev) = self.map.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.weight);
            self.order.remove(&prev.tick);
        }
        while self.total_bytes.saturating_add(weight) > self.max_bytes {
            let Some((&oldest_tick, oldest_key)) = self.order.iter().next() else {
                break;
            };
            let oldest_key = oldest_key.clone();
            self.order.remove(&oldest_tick);
            if let Some(evicted) = self.map.remove(&oldest_key) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.weight);
            }
        }
        let tick = self.next_tick();
        self.total_bytes = self.total_bytes.saturating_add(weight);
        self.order.insert(tick, key.clone());
        self.map.insert(
            key,
            LruEntry {
                value,
                weight,
                tick,
            },
        );
    }

    fn evict_oldest(&mut self) -> bool {
        let Some((&oldest_tick, oldest_key)) = self.order.iter().next() else {
            return false;
        };
        let oldest_key = oldest_key.clone();
        self.order.remove(&oldest_tick);
        if let Some(evicted) = self.map.remove(&oldest_key) {
            self.total_bytes = self.total_bytes.saturating_sub(evicted.weight);
        }
        true
    }

    fn evict_to_bytes(&mut self, target_bytes: usize) -> usize {
        let before = self.total_bytes;
        while self.total_bytes > target_bytes {
            if !self.evict_oldest() {
                break;
            }
        }
        if self.map.is_empty() || self.map.capacity() > self.map.len().saturating_mul(4) + 64 {
            self.map.shrink_to_fit();
        }
        before.saturating_sub(self.total_bytes)
    }

    fn clear(&mut self) {
        self.map.clear();
        self.map.shrink_to_fit();
        self.order.clear();
        self.total_bytes = 0;
        self.clock = 0;
    }

    fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

/// Thread-safe byte-bounded LRU map keyed by [`Hash128`].
#[derive(Debug)]
struct SyncFnCache<V> {
    inner: Mutex<BoundedLru<Hash128, V>>,
    hit_counter: &'static str,
}

impl<V: Clone> SyncFnCache<V> {
    fn new(max_bytes: usize, hit_counter: &'static str) -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(max_bytes)),
            hit_counter,
        }
    }

    fn get_single(&self, key: Hash128) -> Option<V> {
        let hit = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned();
        if hit.is_some() {
            record_daemon_profile_hit(self.hit_counter);
        }
        hit
    }

    fn insert_single(&self, key: Hash128, value: V, weight: usize) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, value, weight);
    }

    fn get_batch(&self, keys: &[Hash128]) -> Vec<Option<V>> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out = Vec::with_capacity(keys.len());
        let mut any_hit = false;
        for &k in keys {
            if let Some(v) = guard.get(&k) {
                any_hit = true;
                out.push(Some(v.clone()));
            } else {
                out.push(None);
            }
        }
        drop(guard);
        if any_hit {
            record_daemon_profile_hit(self.hit_counter);
        }
        out
    }

    fn insert_batch(&self, entries: impl IntoIterator<Item = (Hash128, V, usize)>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (k, v, weight) in entries {
            guard.insert(k, v, weight);
        }
    }

    fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_bytes()
    }

    fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict_to_bytes(target_bytes)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

/// Structural fingerprint bucket for O(1) `Arc<Interns>` lookup (always confirmed by
/// [`Arc::ptr_eq`] against a strongly retained `Arc<Interns>` handle so allocator ABA reuse is
/// impossible).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct InternsArcBucketKey {
    types_len: usize,
    strings_len: usize,
    header_hash: Hash128,
}

impl InternsArcBucketKey {
    fn of(interns: &Interns) -> Self {
        Self {
            types_len: interns.types.len(),
            strings_len: interns.strings_len(),
            header_hash: hash_type_table_header(interns),
        }
    }
}

#[derive(Clone, Debug)]
struct CachedArcUniverse {
    /// Retained strong `Arc<Interns>` guaranteeing `Arc::ptr_eq` is 100% ABA-free.
    interns: Arc<Interns>,
    universe: UniverseTypeTable,
    raw_ins: Option<Hash128>,
    tick: u64,
}

const UNIVERSE_ARC_MAX_ENTRIES: usize = 1024;

#[derive(Debug, Default)]
struct UniverseArcCache {
    clock: u64,
    total_entries: usize,
    buckets: BTreeMap<InternsArcBucketKey, Vec<CachedArcUniverse>>,
}

impl UniverseArcCache {
    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn get(&mut self, arc: &Arc<Interns>) -> Option<(UniverseTypeTable, Option<Hash128>)> {
        let key = InternsArcBucketKey::of(arc);
        let tick = self.next_tick();
        let bucket = self.buckets.get_mut(&key)?;
        for entry in bucket.iter_mut() {
            if Arc::ptr_eq(&entry.interns, arc) {
                entry.tick = tick;
                return Some((entry.universe.clone(), entry.raw_ins));
            }
        }
        None
    }

    fn insert(&mut self, arc: Arc<Interns>, universe: UniverseTypeTable, raw_ins: Option<Hash128>) {
        let key = InternsArcBucketKey::of(&arc);
        let tick = self.next_tick();
        let bucket = self.buckets.entry(key).or_default();
        for entry in bucket.iter_mut() {
            if Arc::ptr_eq(&entry.interns, &arc) {
                if entry.raw_ins.is_none() && raw_ins.is_some() {
                    entry.raw_ins = raw_ins;
                }
                entry.tick = tick;
                return;
            }
        }
        bucket.push(CachedArcUniverse {
            interns: arc,
            universe,
            raw_ins,
            tick,
        });
        self.total_entries += 1;
        while self.total_entries > UNIVERSE_ARC_MAX_ENTRIES {
            let oldest = self
                .buckets
                .iter()
                .flat_map(|(&bk, entries)| {
                    entries
                        .iter()
                        .enumerate()
                        .map(move |(idx, e)| (e.tick, bk, idx))
                })
                .min_by_key(|&(t, _, _)| t);
            let Some((_, bk, idx)) = oldest else {
                break;
            };
            let remove_bucket = if let Some(entries) = self.buckets.get_mut(&bk) {
                entries.swap_remove(idx);
                self.total_entries = self.total_entries.saturating_sub(1);
                entries.is_empty()
            } else {
                false
            };
            if remove_bucket {
                self.buckets.remove(&bk);
            }
        }
    }

    fn estimated_bytes(&self) -> usize {
        let mut total = 0usize;
        for entries in self.buckets.values() {
            for e in entries {
                total = total
                    .saturating_add(4096)
                    .saturating_add(e.universe.entries.len().saturating_mul(32));
            }
        }
        total
    }

    fn evict_oldest(&mut self) -> usize {
        let oldest = self
            .buckets
            .iter()
            .flat_map(|(&bk, entries)| {
                entries
                    .iter()
                    .enumerate()
                    .map(move |(idx, e)| (e.tick, bk, idx))
            })
            .min_by_key(|&(t, _, _)| t);
        let Some((_, bk, idx)) = oldest else {
            return 0;
        };
        let mut freed = 0usize;
        let remove_bucket = if let Some(entries) = self.buckets.get_mut(&bk) {
            let evicted = entries.swap_remove(idx);
            freed = 4096usize.saturating_add(evicted.universe.entries.len().saturating_mul(32));
            self.total_entries = self.total_entries.saturating_sub(1);
            entries.is_empty()
        } else {
            false
        };
        if remove_bucket {
            self.buckets.remove(&bk);
        }
        freed
    }

    fn trim_to_bytes(&mut self, target_bytes: usize) -> usize {
        let mut cur = self.estimated_bytes();
        let before = cur;
        while cur > target_bytes {
            let freed = self.evict_oldest();
            if freed == 0 {
                break;
            }
            cur = cur.saturating_sub(freed);
        }
        before.saturating_sub(cur)
    }

    fn clear(&mut self) {
        self.buckets.clear();
        self.total_entries = 0;
        self.clock = 0;
    }
}

// -------------------------------------------------------------------------------------------
// Whole-program snapshot cache with exact + bounded literal-blind equivalence matching
// -------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SnapshotEntry<T> {
    fn_exact_hashes: Arc<BTreeMap<JsName, Hash128>>,
    fn_equiv_hashes: Option<Arc<BTreeMap<JsName, Hash128>>>,
    value: T,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SnapshotMatchOutcome {
    Hit,
    KeySetMismatch,
    TooManyDiffs,
    EquivNone,
    EquivDiff,
}

impl<T> SnapshotEntry<T> {
    fn check_match(
        &self,
        cur_exact: &BTreeMap<JsName, Hash128>,
        mut compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> SnapshotMatchOutcome {
        if self.fn_exact_hashes.len() != cur_exact.len() {
            return SnapshotMatchOutcome::KeySetMismatch;
        }
        let mut changed: Vec<&JsName> = Vec::new();
        for ((prev_name, prev_hash), (cur_name, cur_hash)) in
            self.fn_exact_hashes.iter().zip(cur_exact.iter())
        {
            if prev_name != cur_name {
                return SnapshotMatchOutcome::KeySetMismatch;
            }
            if prev_hash != cur_hash {
                changed.push(cur_name);
                if changed.len() > MAX_EQUIV_DIFF_FUNCS {
                    return SnapshotMatchOutcome::TooManyDiffs;
                }
            }
        }
        if changed.is_empty() {
            return SnapshotMatchOutcome::Hit;
        }
        let Some(ref cached_equivs) = self.fn_equiv_hashes else {
            return SnapshotMatchOutcome::EquivNone;
        };
        for name in changed {
            let Some(&prev_eq) = cached_equivs.get(name) else {
                return SnapshotMatchOutcome::EquivNone;
            };
            let Some(cur_eq) = compute_equiv(name) else {
                return SnapshotMatchOutcome::EquivNone;
            };
            if prev_eq != cur_eq {
                return SnapshotMatchOutcome::EquivDiff;
            }
        }
        SnapshotMatchOutcome::Hit
    }
}

#[derive(Debug)]
struct SnapshotCache<T> {
    inner: Mutex<BoundedLru<Hash128, SnapshotEntry<T>>>,
    hit_counter: &'static str,
}

impl<T: Clone> SnapshotCache<T> {
    fn new(max_bytes: usize, hit_counter: &'static str) -> Self {
        Self {
            inner: Mutex::new(BoundedLru::new(max_bytes)),
            hit_counter,
        }
    }

    fn probe(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<T> {
        self.probe_validated(env_digest, cur_exact, compute_equiv, |_| true)
    }

    fn probe_validated(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
        validate: impl FnOnce(&T) -> bool,
    ) -> Option<T> {
        enum ProbeOutcome<T> {
            Hit(T),
            Cold,
            Miss(&'static str),
        }
        let outcome = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.is_empty() {
                ProbeOutcome::Cold
            } else if let Some(entry) = guard.get(&env_digest) {
                match entry.check_match(cur_exact, compute_equiv) {
                    SnapshotMatchOutcome::Hit => {
                        if validate(&entry.value) {
                            ProbeOutcome::Hit(entry.value.clone())
                        } else {
                            ProbeOutcome::Miss("daemon.post_o_miss.validate")
                        }
                    }
                    SnapshotMatchOutcome::KeySetMismatch => {
                        ProbeOutcome::Miss("daemon.post_o_miss.key_set")
                    }
                    SnapshotMatchOutcome::TooManyDiffs => {
                        ProbeOutcome::Miss("daemon.post_o_miss.too_many_diffs")
                    }
                    SnapshotMatchOutcome::EquivNone => {
                        ProbeOutcome::Miss("daemon.post_o_miss.equiv_none")
                    }
                    SnapshotMatchOutcome::EquivDiff => {
                        ProbeOutcome::Miss("daemon.post_o_miss.equiv_diff")
                    }
                }
            } else {
                ProbeOutcome::Miss("daemon.post_o_miss.env_digest")
            }
        };
        match outcome {
            ProbeOutcome::Hit(val) => {
                record_daemon_profile_hit(self.hit_counter);
                Some(val)
            }
            ProbeOutcome::Cold => None,
            ProbeOutcome::Miss(reason) => {
                record_daemon_profile_hit(reason);
                None
            }
        }
    }

    fn probe_exact(&self, env_digest: Hash128, cur_exact: &BTreeMap<JsName, Hash128>) -> Option<T> {
        self.probe(env_digest, cur_exact, |_| None)
    }

    fn insert(
        &self,
        env_digest: Hash128,
        fn_exact_hashes: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv_hashes: Option<Arc<BTreeMap<JsName, Hash128>>>,
        value: T,
        weight: usize,
    ) {
        let entry_weight = weight.saturating_add(fn_exact_hashes.len().saturating_mul(64));
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(
            env_digest,
            SnapshotEntry {
                fn_exact_hashes,
                fn_equiv_hashes,
                value,
            },
            entry_weight,
        );
        while guard.len() > MAX_SNAPSHOT_ENTRIES {
            if !guard.evict_oldest() {
                break;
            }
        }
    }

    fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_bytes()
    }

    fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict_to_bytes(target_bytes)
    }

    fn clear(&self) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

// -------------------------------------------------------------------------------------------
// Cached payload structs owned exclusively by PostOB1MemCache
// -------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct CachedNativeTypesOutcome {
    pub(crate) outcome: Arc<ReprOutcome>,
    /// Per-function interns binding digest for each synthesized `ssa_bodies` entry (covering the
    /// live input function's canonical `exact`, item metadata, `origins`, and every raw ID +
    /// transitive type closure referenced by the cached `ssa_func`), verified fail-closed on
    /// snapshot hit without false-invalidating on unrelated CGU string churn.
    pub(crate) ssa_body_binding_hashes: BTreeMap<JsName, Hash128>,
    /// Exact (non-constant-erasing) per-function digests for every function whose exact body or
    /// constants directly shaped `outcome` (`outcome.bodies`, `outcome.map_inline_ops`,
    /// `outcome.rc_cell_ops`, and `outcome.exact_body_deps`, such as `HashSet::retain` /
    /// `HashMap::retain` predicate closures and proven pure trait helpers). `None` records that
    /// the item was absent from `fn_exact` (hence covered verbatim by `non_fn_digest` inside
    /// `env_digest`) and must remain absent on snapshot hit.
    pub(crate) exact_body_dep_hashes: BTreeMap<JsName, Option<Hash128>>,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedPostOHeapResult {
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) analysis: HeapAnalysis,
    pub(crate) post_o_str_prov: Option<Arc<CachedPostOStrProv>>,
    pub(crate) smi_u32_fields: BTreeSet<(TypeId, u32)>,
    pub(crate) split_i64_fields: BTreeSet<(TypeId, u32)>,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedPruneDropsResult {
    pub(crate) modified_funcs: BTreeMap<JsName, Arc<VerifiedFunc<PreAbi>>>,
    /// Pre-mutation `local_raw_id` for each modified function, validated fail-closed on snapshot
    /// hit so a cached `VerifiedFunc` can never be restored over an edited or raw-ID-shifted body.
    pub(crate) touched_input_local_raw_hashes: BTreeMap<JsName, Hash128>,
}

/// Cached whole-program outcome of `opt::dead_static_once::run` keyed by environment + exact/equiv
/// digests and validated fail-closed against `local_raw_id` and post-rewrite output-to-interns
/// binding of every modified function.
#[derive(Clone, Debug)]
pub(crate) struct CachedDeadStaticOnceResult {
    pub(crate) modified_funcs: BTreeMap<JsName, Arc<VerifiedFunc<PreAbi>>>,
    pub(crate) touched_input_local_raw_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) touched_output_binding_hashes: BTreeMap<JsName, Hash128>,
}

/// Cached rewritten function paired with optional updated `Interns` and final `item.refs` set.
pub(crate) type CachedPromotedSymbolFn = (
    Arc<VerifiedFunc<PreAbi>>,
    Option<Arc<Interns>>,
    BTreeSet<JsName>,
);

/// Cached whole-program outcome of `opt::dead_static_once::promote_pure_symbol_once` keyed by
/// environment + exact/equiv digests and validated fail-closed against `local_raw_id` plus either
/// output-to-interns binding (when `Interns` is untouched) or `Decoded` `raw_id` + `origins`
/// compatibility (when `Interns` was replaced).
#[derive(Clone, Debug)]
pub(crate) struct CachedPromoteSymbolOnceResult {
    pub(crate) modified_funcs: BTreeMap<JsName, CachedPromotedSymbolFn>,
    pub(crate) touched_input_local_raw_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) touched_input_raw_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) touched_output_binding_hashes: BTreeMap<JsName, Hash128>,
}

#[derive(Clone, Debug)]
pub(crate) struct CachedReactMemoResult {
    pub(crate) modified_funcs: BTreeMap<JsName, (VerifiedFunc<PreAbi>, Option<Arc<Interns>>)>,
    pub(crate) extra_refs_added: BTreeMap<JsName, BTreeSet<JsName>>,
    pub(crate) touched: BTreeSet<JsName>,
    pub(crate) report: Option<ReactArtifactReport>,
    pub(crate) post_memo_fn_digests: BTreeMap<JsName, CachedStageFnDigest>,
}

/// Whole-program React display-text equivalence snapshot for `b1_react_memo`.
///
/// Keyed by `(env_digest, program_react_equiv)` and validated fail-closed against
/// `local_raw_id` / `raw_id` / `origins` for every modified function and every VDOM-report
/// registration caller, and strictly disabled when Direct-DOM island dispatch is active.
#[derive(Clone, Debug)]
pub(crate) struct CachedReactMemoEquivResult {
    pub(crate) modified_funcs: BTreeMap<JsName, CachedModifiedFn>,
    /// Per-function `OriginTable` captured alongside `modified_funcs`'s `Some(Arc<Interns>)` so
    /// replaying a cached `Arc<Interns>` onto an `EvictedFn` keeps `OriginTable` `SourceFactId`s
    /// mutually consistent with the restored `Arc<Interns>` across `phase_o_partial_hit` subsets.
    pub(crate) modified_origins: BTreeMap<JsName, Arc<OriginTable>>,
    pub(crate) extra_refs_added: BTreeMap<JsName, BTreeSet<JsName>>,
    pub(crate) touched: BTreeSet<JsName>,
    pub(crate) report: Option<ReactArtifactReport>,
    pub(crate) touched_input_local_raw_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) touched_input_raw_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) report_reg_caller_local_raw_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) post_memo_fn_digests: BTreeMap<JsName, CachedStageFnDigest>,
}

/// Per-function cached outcome of `b1_field_effects.opt` keyed by `(fn_raw_id_hash, carrier_policy,
/// opts_digest, witness_enabled, field_effects_digest)`.
#[derive(Clone, Debug)]
pub(crate) enum FieldEffectsOptDecision {
    /// Function IR was unchanged by `optimize_verified_field_effects_prepass`: keep the existing
    /// `VerifiedFunc` in place with zero cloning.
    Unchanged(OptStats),
    /// Function IR was modified: install this cached `VerifiedFunc`.
    Changed {
        func: Arc<VerifiedFunc<AbiRewritten>>,
        stats: OptStats,
    },
}

/// Compact per-function drop/CFG summary cached across links so `opt::prune_drops` skips
/// drop-free and loop-free functions in O(1) without re-scanning ops or building `Cfg::of(func)`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "four independent cached per-function boolean predicates for prune_drops fast skipping"
)]
#[derive(Clone, Debug)]
pub(crate) struct PruneDropsFnMeta {
    pub(crate) has_non_none_drop: bool,
    pub(crate) has_cycle: bool,
    pub(crate) is_empty_return: bool,
    pub(crate) direct_drop_targets: Vec<JsName>,
    pub(crate) has_dyn_drop: bool,
}

/// Cached per-function fixpoint scan result for `analysis::heap::run_reachability`.
#[derive(Clone, Debug)]
pub(crate) struct CachedHeapFixpointFnScan {
    pub(crate) flags_bits: u16,
    pub(crate) raw_alloc_reach: RawAllocReach,
    pub(crate) vec_internally_accessed: TrackedSet<TypeId>,
    pub(crate) unowned_vec_consumers: BTreeSet<TypeId>,
    pub(crate) hook_bits: u8,
    pub(crate) rc_retyped_types: BTreeSet<TypeId>,
    pub(crate) addr_taken_items: BTreeSet<JsName>,
}

/// Cached per-function post-convergence scan result for `analysis::heap::finish_post_convergence_scans`.
#[derive(Clone, Debug)]
pub(crate) struct CachedHeapPostConvFnScan {
    pub(crate) box_acc: BoxScanAcc,
    pub(crate) has_int_to_ptr: bool,
    pub(crate) world2_flags: World2FuncFlags,
    pub(crate) packed_arr_candidates: BTreeSet<TypeId>,
    pub(crate) packed_arr_disqualified: BTreeSet<TypeId>,
    pub(crate) smi_arr_cloned: BTreeSet<TypeId>,
    pub(crate) smi_arr_stack_pushed: BTreeSet<TypeId>,
    pub(crate) smi_arr_stack_popped: BTreeSet<TypeId>,
    pub(crate) smi_arr_stack_bulk: BTreeSet<TypeId>,
    pub(crate) smi_arr_disqualified: BTreeSet<TypeId>,
    pub(crate) bare_arr_disqualified: BTreeSet<TypeId>,
    pub(crate) unboxed_box_candidates: BTreeMap<TypeId, (DefinitionId, Vec<TypeId>)>,
    pub(crate) unboxed_box_disqualified: BTreeSet<TypeId>,
}

/// Cached per-function local effect scan result for `analysis::field_effects::compute_fn_effects`.
#[derive(Clone, Debug)]
pub(crate) struct CachedFieldEffectsLocalScan {
    pub(crate) summary: FnEffectSummary,
    pub(crate) callees: Vec<JsName>,
}

/// Cached per-function immutable-field audit result for `analysis::field_effects::compute_immutable_fields`.
#[derive(Clone, Debug)]
pub(crate) enum CachedFieldEffectsImmutScan {
    Ok(PerFuncImmutAudit),
    FailClosed(Option<String>),
}

/// Cached per-function scan value bundled with exact callee-digest dependencies for sound
/// validation when a scanner inspects direct callees' IR (`native_types`, `soa_vec`).
#[derive(Clone, Debug)]
pub(crate) struct CachedDepFnScan<T> {
    pub(crate) value: T,
    pub(crate) dep_callees: Vec<(JsName, Hash128)>,
}

impl<T> CachedDepFnScan<T> {
    pub(crate) fn deps_valid(&self, cur_exact: &BTreeMap<JsName, Hash128>) -> bool {
        self.dep_callees
            .iter()
            .all(|(name, hash)| cur_exact.get(name) == Some(hash))
    }
}

/// Cached per-function round-1 local purity & clone-purity result for `opt::react_memo`.
#[derive(Clone, Debug)]
pub(crate) struct CachedReactPurityFnScan {
    pub(crate) render: Option<LocalPurityInfo>,
    pub(crate) clone_callees: Option<Vec<JsName>>,
}

/// Zero-copy cache wrapper for per-function analysis deltas so empty scans (85–95% of functions)
/// pay zero heap allocation, zero cloning, and zero merge work.
#[derive(Clone, Debug)]
pub(crate) enum CachedDelta<T> {
    Empty,
    NonEmpty(Arc<T>),
}

/// Cached per-component outcome of `opt::react_memo::scopes`.
#[derive(Clone, Debug)]
pub(crate) enum CachedReactScopeResult {
    Unchanged,
    Modified {
        func: Arc<VerifiedFunc<PreAbi>>,
        /// Digest of `SynthIds` produced by `ensure_synth_interns` when `func` was built, or
        /// `None` if only pre-planning cleanup committed (without mutating `Interns`).
        synth_ids_hash: Option<Hash128>,
        scope_count: u32,
    },
}

/// Cached per-function outcome of `opt::react_memo::callbacks`.
#[derive(Clone, Debug)]
pub(crate) enum CachedReactCallbackResult {
    Unchanged,
    Modified {
        func: Arc<VerifiedFunc<PreAbi>>,
        /// Digest of `MemoInternIds` produced by `ensure_memo_interns` when `func` was built.
        memo_ids_hash: Hash128,
        edit_count: u32,
    },
}

/// Cached per-function Phase-2 rewrite outcome for `opt::react_memo::unbox_scalar`.
#[derive(Clone, Debug)]
pub(crate) enum CachedReactUnboxFnResult {
    NoSites,
    Failed,
    Rewritten {
        func: Arc<VerifiedFunc<PreAbi>>,
        interns: Arc<Interns>,
        extra_refs: BTreeSet<JsName>,
        input_raw_hash: Hash128,
    },
}

/// Cached whole-program outcome of `opt::react_memo::keyed` keyed by `program_react_equiv_digest`
/// and validated against function-local raw-ID hashes plus `ensure_synth_interns` ID digests for
/// all modified functions.
#[derive(Clone, Debug)]
pub(crate) struct CachedReactKeyedResult {
    pub(crate) modified_funcs: BTreeMap<JsName, (Arc<VerifiedFunc<PreAbi>>, Hash128)>,
    pub(crate) touched: BTreeSet<JsName>,
    pub(crate) owner_counts: BTreeMap<JsName, u32>,
    pub(crate) touched_input_local_raw_hashes: BTreeMap<JsName, Hash128>,
}

/// Cached rewritten function paired with an optional shared `Interns` snapshot.
pub(crate) type CachedModifiedFn = (Arc<VerifiedFunc<PreAbi>>, Option<Arc<Interns>>);

/// Cached whole-program outcome of `opt::react_memo::zero_copy` keyed by
/// `program_react_equiv_digest` and validated against input raw-ID hashes for all modified
/// functions.
#[derive(Clone, Debug)]
pub(crate) struct CachedReactZeroCopyResult {
    pub(crate) modified_funcs: BTreeMap<JsName, CachedModifiedFn>,
    pub(crate) touched: BTreeSet<JsName>,
    pub(crate) slots: u32,
    pub(crate) touched_input_local_raw_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) touched_input_raw_hashes: BTreeMap<JsName, Hash128>,
}

/// Cached per-function host-args-readonly scan result for `opt::react_memo::analysis`.
#[derive(Clone, Debug)]
pub(crate) struct CachedReactHostRoFnScan {
    pub(crate) callees: Option<Vec<JsName>>,
}

/// Cached Pre-O per-function canonical digest bundle (`need_raw = false`) for `b1_native_types`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CachedPreOFnDigest {
    pub(crate) exact: Hash128,
    pub(crate) fn_types: Hash128,
    pub(crate) has_erasable_non_react: bool,
    pub(crate) has_erasable_react_str: bool,
    pub(crate) has_react_memo_marker: bool,
}

/// Cached per-function full canonical + raw digest bundle (`need_raw = true`) for Post-O /
/// Post-ABI partition digest caches and cached `b1_install_fat_region` deltas.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CachedStageFnDigest {
    pub(crate) exact: Hash128,
    pub(crate) raw: Hash128,
    pub(crate) local_raw: Hash128,
    pub(crate) fn_types: Hash128,
    pub(crate) has_erasable_non_react: bool,
    pub(crate) has_erasable_react_str: bool,
    pub(crate) has_react_memo_marker: bool,
}

/// Identifies how a cached partition function's `Interns` is validated on hit.
#[derive(Clone, Debug)]
enum PartitionInternsRef {
    /// Retained strong `Arc<Interns>` validated via [`Arc::ptr_eq`] (100% immune to allocator ABA).
    SharedArc(Arc<Interns>),
    /// Unspecialized raw backing-object `Interns` (`extract_linked_interns_arc(item).is_none()`),
    /// validated via `SectionId::Interns` content checksum.
    RawObject(Hash128),
}

/// Cached per-partition Post-O `StageFnDigests` slice.
///
/// Retains strong [`Arc<Interns>`] handles in `interns_pool` so [`Arc::ptr_eq`] validation on
/// cache hit is 100% immune to allocator ABA address reuse across drops, and also supports
/// unspecialized raw backing-object `Interns` validated by `SectionId::Interns` checksum.
#[derive(Clone, Debug)]
pub(crate) struct CachedPartitionStageDigests {
    fns: BTreeMap<JsName, CachedStageFnDigest>,
    universes: Vec<UniverseTypeTable>,
    universe_by_fn: BTreeMap<JsName, u32>,
    interns_pool: Vec<(PartitionInternsRef, u32, Hash128)>,
    fn_interns_idx: Vec<(JsName, u32)>,
}

/// Cached per-partition Post-ABI `StageFnDigests` delta over only the functions touched or cloned
/// by that partition's [`AbiPlan`].
///
/// Validated fail-closed against exact [`FlatSig`] equality (`expected_flat`, `expected_target_sigs`)
/// and [`Arc::ptr_eq`] (with bit-exact `raw_ins` fallback) on retained `interns_pool`.
#[derive(Clone, Debug)]
pub(crate) struct CachedPartitionPostAbiDigests {
    pub(crate) fns: BTreeMap<JsName, CachedStageFnDigest>,
    pub(crate) expected_flat: BTreeMap<ItemId, FlatSig>,
    pub(crate) expected_target_sigs: Vec<(JsName, Option<FlatSig>)>,
    pub(crate) interns_pool: Vec<(Arc<Interns>, Option<Hash128>)>,
    pub(crate) fn_interns_idx: Vec<(JsName, u32)>,
}

/// Whole-program diff-based Layer-1 snapshot for `b1_field_effects.opt`.
///
/// Reuses cached per-function outcomes in O(|live|) for every function whose `local_raw_id`
/// matches the snapshot while running `optimize_verified_field_effects_prepass` ONLY for the
/// handful of functions whose `local_raw_id` changed.
#[derive(Clone, Debug)]
pub(crate) struct CachedFieldEffectsOptSnapshot {
    pub(crate) fn_local_raw_hashes: Arc<BTreeMap<JsName, Hash128>>,
    pub(crate) modified_funcs: BTreeMap<JsName, (Arc<VerifiedFunc<AbiRewritten>>, OptStats)>,
    pub(crate) modified_fn_digests: BTreeMap<JsName, CachedStageFnDigest>,
    pub(crate) unchanged_nonzero_stats: Vec<(JsName, OptStats)>,
}

/// Cloneable cache mirror of [`InstalledStrRegion`] for [`CachedInstallFatRegion`].
#[derive(Clone, Debug)]
pub(crate) enum CachedInstalledStrRegion {
    UniformBytes,
    UniformFat,
    PartitionedFat {
        fat_items: BTreeSet<JsName>,
        added_items: BTreeSet<JsName>,
        added_item_ids: Vec<ItemId>,
        fat_call_retargets: crate::lower::CallRetargets,
        bstr_call_retargets: crate::lower::CallRetargets,
        fat_vtables: Option<VtableIndex>,
        abi_excluded_ids: BTreeSet<ItemId>,
    },
    HostUtf16Whole,
    HostUtf16Partition {
        host_items: BTreeSet<JsName>,
        added_items: BTreeSet<JsName>,
        host_call_retargets: crate::lower::CallRetargets,
        abi_excluded_ids: BTreeSet<ItemId>,
    },
}

impl CachedInstalledStrRegion {
    pub(crate) fn from_installed(r: &InstalledStrRegion) -> Self {
        match r {
            InstalledStrRegion::UniformBytes => Self::UniformBytes,
            InstalledStrRegion::UniformFat => Self::UniformFat,
            InstalledStrRegion::PartitionedFat(active) => Self::PartitionedFat {
                fat_items: active.fat_items.clone(),
                added_items: active.added_items.clone(),
                added_item_ids: active.added_item_ids.clone(),
                fat_call_retargets: active.fat_call_retargets.clone(),
                bstr_call_retargets: active.bstr_call_retargets.clone(),
                fat_vtables: active.fat_vtables.clone(),
                abi_excluded_ids: active.abi_excluded_ids.clone(),
            },
            InstalledStrRegion::HostUtf16Whole => Self::HostUtf16Whole,
            InstalledStrRegion::HostUtf16Partition(active) => Self::HostUtf16Partition {
                host_items: active.host_items.clone(),
                added_items: active.added_items.clone(),
                host_call_retargets: active.host_call_retargets.clone(),
                abi_excluded_ids: active.abi_excluded_ids.clone(),
            },
        }
    }

    pub(crate) fn to_installed(&self) -> InstalledStrRegion {
        match self {
            Self::UniformBytes => InstalledStrRegion::UniformBytes,
            Self::UniformFat => InstalledStrRegion::UniformFat,
            Self::PartitionedFat {
                fat_items,
                added_items,
                added_item_ids,
                fat_call_retargets,
                bstr_call_retargets,
                fat_vtables,
                abi_excluded_ids,
            } => InstalledStrRegion::PartitionedFat(Box::new(ActiveFatRegion {
                fat_items: fat_items.clone(),
                added_items: added_items.clone(),
                added_item_ids: added_item_ids.clone(),
                fat_call_retargets: fat_call_retargets.clone(),
                bstr_call_retargets: bstr_call_retargets.clone(),
                fat_vtables: fat_vtables.clone(),
                abi_excluded_ids: abi_excluded_ids.clone(),
            })),
            Self::HostUtf16Whole => InstalledStrRegion::HostUtf16Whole,
            Self::HostUtf16Partition {
                host_items,
                added_items,
                host_call_retargets,
                abi_excluded_ids,
            } => InstalledStrRegion::HostUtf16Partition(Box::new(ActiveHostRegionInstalled {
                host_items: host_items.clone(),
                added_items: added_items.clone(),
                host_call_retargets: host_call_retargets.clone(),
                abi_excluded_ids: abi_excluded_ids.clone(),
            })),
        }
    }
}

/// Cached whole-program installation delta of `fat_region::install_fat_region_and_bodies_no_undo`.
///
/// Validates fail-closed against `local_raw_id` of every cloned/remapped source item, replays
/// cached `modified_existing_funcs` for unchanged `fat_only` items, and applies exact
/// `retarget_direct_items` + `map_call_semantics` only to the 0..=32 edited `fat_only` items.
#[derive(Clone, Debug)]
pub(crate) struct CachedInstallFatRegion {
    pub(crate) str_region: CachedInstalledStrRegion,
    pub(crate) fat_str_opt: FatStrOptCtx,
    pub(crate) disabled_native_string: bool,
    pub(crate) added_table_items: BTreeMap<JsName, LinkItem>,
    pub(crate) updated_vtable_items: BTreeMap<JsName, LinkItem>,
    pub(crate) added_funcs: BTreeMap<JsName, Arc<VerifiedFunc<PreAbi>>>,
    pub(crate) added_repr_bodies: BTreeMap<JsName, NativeBody>,
    pub(crate) added_item_index: Vec<(ItemId, ItemEntry)>,
    pub(crate) modified_existing_funcs: BTreeMap<JsName, (Hash128, Arc<VerifiedFunc<PreAbi>>)>,
    pub(crate) cloned_source_local_raw_hashes: BTreeMap<JsName, Hash128>,
    pub(crate) pre_install_fn_local_raw: BTreeMap<JsName, Hash128>,
    pub(crate) region_id_retargets: BTreeMap<ItemId, ItemId>,
    pub(crate) region_name_retargets: BTreeMap<JsName, ItemId>,
    pub(crate) std_id_retargets: BTreeMap<ItemId, ItemId>,
    pub(crate) std_name_retargets: BTreeMap<JsName, ItemId>,
    pub(crate) map_bridged_nstr_semantics: bool,
    pub(crate) can_replay_edited_fat_only: bool,
    pub(crate) added_fn_digests: BTreeMap<JsName, CachedStageFnDigest>,
    pub(crate) modified_fn_digests: BTreeMap<JsName, CachedStageFnDigest>,
}

/// Cached whole-program `(identity_free_array_params, windowed_chunk_slice_params)` result for
/// `b1_array_identity`.
#[derive(Clone, Debug)]
pub(crate) struct CachedArrayIdentityResult {
    pub(crate) id_free: BTreeMap<JsName, u64>,
    pub(crate) windowed: BTreeMap<JsName, u64>,
}

/// Partition-level input for [`StageFnDigests::advance_to_post_abi_cached`].
pub(crate) struct PostAbiGroupDigestInput<'a> {
    pub(crate) plan: &'a AbiPlan,
    pub(crate) dirty_fns: Vec<JsName>,
    pub(crate) site_retargeted: BTreeSet<JsName>,
}

// -------------------------------------------------------------------------------------------
// Unified `PostOB1MemCache` (owned by `LinkCaches::post_o_b1` in daemon.rs)
// -------------------------------------------------------------------------------------------

#[derive(Debug)]
pub(crate) struct PostOB1MemCache {
    // Whole-program Layer-1 snapshot caches:
    dead_static_once: SnapshotCache<CachedDeadStaticOnceResult>,
    promote_symbol_once: SnapshotCache<CachedPromoteSymbolOnceResult>,
    post_o_heap: SnapshotCache<CachedPostOHeapResult>,
    native_types: SnapshotCache<CachedNativeTypesOutcome>,
    soa_plan: SnapshotCache<SoaPlan>,
    fat_region: SnapshotCache<FatStrRegion>,
    install_fat_region: SnapshotCache<Arc<CachedInstallFatRegion>>,
    host_str_region: SnapshotCache<HostStrRegion>,
    utf16_str: SnapshotCache<Utf16StrPlan>,
    array_identity: SnapshotCache<Arc<CachedArrayIdentityResult>>,
    flat_i64: SnapshotCache<FlatI64ArrayPlan>,
    flat_fields: SnapshotCache<FlatFieldsPlan>,
    field_effects: SnapshotCache<Arc<FieldEffects>>,
    field_effects_opt_snapshot: Mutex<BoundedLru<Hash128, Arc<CachedFieldEffectsOptSnapshot>>>,
    prune_drops: SnapshotCache<CachedPruneDropsResult>,
    react_memo: SnapshotCache<CachedReactMemoResult>,

    // StageFnDigests incremental & partition caches:
    pre_o_fn_digests: SyncFnCache<CachedPreOFnDigest>,
    universe_by_obj: SyncFnCache<UniverseTypeTable>,
    universe_by_arc: Mutex<UniverseArcCache>,
    non_fn_closure_digests: SyncFnCache<Hash128>,
    part_post_o_digests: SyncFnCache<Arc<CachedPartitionStageDigests>>,
    part_post_abi_digests: SyncFnCache<Arc<CachedPartitionPostAbiDigests>>,

    // Memoized exact -> equiv hashes so snapshot misses never re-hash unchanged functions:
    fn_equiv_by_exact: SyncFnCache<Hash128>,
    react_fn_equiv_by_exact: SyncFnCache<Hash128>,

    // React incremental & react-equiv snapshot caches:
    react_memo_equiv: SyncFnCache<Arc<CachedReactMemoEquivResult>>,
    react_hookless_targets: SyncFnCache<Arc<Vec<JsName>>>,
    react_program_facts: SyncFnCache<Arc<ProgramReactFacts>>,
    react_zero_copy: SyncFnCache<Arc<CachedReactZeroCopyResult>>,
    react_unbox_plan: SyncFnCache<Arc<UnboxScalarPhase1Plan>>,
    react_unbox_fn: SyncFnCache<CachedReactUnboxFnResult>,
    react_scopes_fn: SyncFnCache<CachedReactScopeResult>,
    react_callbacks_fn: SyncFnCache<CachedReactCallbackResult>,
    react_keyed: SyncFnCache<Arc<CachedReactKeyedResult>>,

    // Per-function Layer-2 incremental scan / decision caches:
    field_effects_opt: SyncFnCache<FieldEffectsOptDecision>,
    field_effects_local_scans: SyncFnCache<Arc<CachedFieldEffectsLocalScan>>,
    field_effects_immut_scans: SyncFnCache<Arc<CachedFieldEffectsImmutScan>>,
    prune_drops_fn_meta: SyncFnCache<PruneDropsFnMeta>,
    byte_views_fn_scans: SyncFnCache<CachedDelta<(ByteViewHazard, RawAllocFnSummary)>>,
    heap_fixpoint_fn_scans: SyncFnCache<Arc<CachedHeapFixpointFnScan>>,
    heap_post_conv_fn_scans: SyncFnCache<Arc<CachedHeapPostConvFnScan>>,
    host_str_fn_scans: SyncFnCache<Arc<HostStrFuncScan>>,
    flat_i64_fn_scans: SyncFnCache<CachedDelta<FlatI64FnAuditDelta>>,
    flat_fields_fn_scans: SyncFnCache<CachedDelta<LocalSsaAuditDelta>>,
    soa_fn_scans: SyncFnCache<CachedDelta<CachedDepFnScan<SoaFuncAuditOutcome>>>,
    native_types_fn_scans: SyncFnCache<CachedDelta<CachedDepFnScan<NativeTypesFnAudit>>>,
    react_purity_fn_scans: SyncFnCache<CachedReactPurityFnScan>,
    react_host_ro_fn_scans: SyncFnCache<CachedReactHostRoFnScan>,
}

impl Default for PostOB1MemCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PostOB1MemCache {
    pub(crate) fn new() -> Self {
        Self {
            dead_static_once: SnapshotCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_dso_hit",
            ),
            promote_symbol_once: SnapshotCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_sym_once_hit",
            ),
            post_o_heap: SnapshotCache::new(SNAPSHOT_HEAP_MAX_BYTES, "daemon.post_o_heap_hit"),
            native_types: SnapshotCache::new(
                SNAPSHOT_HEAP_MAX_BYTES,
                "daemon.post_o_native_types_hit",
            ),
            soa_plan: SnapshotCache::new(SNAPSHOT_MEDIUM_MAX_BYTES, "daemon.post_o_soa_hit"),
            fat_region: SnapshotCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_fat_region_hit",
            ),
            install_fat_region: SnapshotCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_install_fat_hit",
            ),
            host_str_region: SnapshotCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_host_str_hit",
            ),
            utf16_str: SnapshotCache::new(SNAPSHOT_SMALL_MAX_BYTES, "daemon.post_o_utf16_str_hit"),
            array_identity: SnapshotCache::new(
                SNAPSHOT_SMALL_MAX_BYTES,
                "daemon.post_o_array_identity_hit",
            ),
            flat_i64: SnapshotCache::new(SNAPSHOT_SMALL_MAX_BYTES, "daemon.post_o_flat_i64_hit"),
            flat_fields: SnapshotCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_flat_fields_hit",
            ),
            field_effects: SnapshotCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_field_effects_hit",
            ),
            field_effects_opt_snapshot: Mutex::new(BoundedLru::new(SNAPSHOT_MEDIUM_MAX_BYTES)),
            prune_drops: SnapshotCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_prune_drops_hit",
            ),
            react_memo: SnapshotCache::new(SNAPSHOT_HEAP_MAX_BYTES, "daemon.post_o_react_memo_hit"),
            pre_o_fn_digests: SyncFnCache::new(
                FN_SCAN_SMALL_MAX_BYTES,
                "daemon.post_o_pre_o_digest_hit",
            ),
            universe_by_obj: SyncFnCache::new(
                FN_SCAN_SMALL_MAX_BYTES,
                "daemon.post_o_universe_hit",
            ),
            universe_by_arc: Mutex::new(UniverseArcCache::default()),
            non_fn_closure_digests: SyncFnCache::new(
                FN_SCAN_SMALL_MAX_BYTES,
                "daemon.post_o_non_fn_closure_hit",
            ),
            part_post_o_digests: SyncFnCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_part_digest_hit",
            ),
            part_post_abi_digests: SyncFnCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_part_abi_digest_hit",
            ),
            fn_equiv_by_exact: SyncFnCache::new(
                FN_SCAN_SMALL_MAX_BYTES,
                "daemon.post_o_fn_equiv_hit",
            ),
            react_fn_equiv_by_exact: SyncFnCache::new(
                FN_SCAN_SMALL_MAX_BYTES,
                "daemon.post_o_react_fn_equiv_hit",
            ),
            react_memo_equiv: SyncFnCache::new(
                SNAPSHOT_HEAP_MAX_BYTES,
                "daemon.post_o_react_memo_hit",
            ),
            react_hookless_targets: SyncFnCache::new(
                SNAPSHOT_SMALL_MAX_BYTES,
                "daemon.post_o_react_hookless_hit",
            ),
            react_program_facts: SyncFnCache::new(
                SNAPSHOT_HEAP_MAX_BYTES,
                "daemon.post_o_react_facts_hit",
            ),
            react_zero_copy: SyncFnCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_react_zc_hit",
            ),
            react_unbox_plan: SyncFnCache::new(
                SNAPSHOT_SMALL_MAX_BYTES,
                "daemon.post_o_react_unbox_plan_hit",
            ),
            react_unbox_fn: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_react_unbox_fn_hit",
            ),
            react_scopes_fn: SyncFnCache::new(
                FN_SCAN_LARGE_MAX_BYTES,
                "daemon.post_o_react_scopes_fn_hit",
            ),
            react_callbacks_fn: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_react_callbacks_fn_hit",
            ),
            react_keyed: SyncFnCache::new(
                SNAPSHOT_MEDIUM_MAX_BYTES,
                "daemon.post_o_react_keyed_hit",
            ),
            field_effects_opt: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_fe_opt_hit",
            ),
            field_effects_local_scans: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_field_effects_fn_hit",
            ),
            field_effects_immut_scans: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_field_effects_fn_hit",
            ),
            prune_drops_fn_meta: SyncFnCache::new(
                FN_SCAN_SMALL_MAX_BYTES,
                "daemon.post_o_prune_drops_fn_hit",
            ),
            byte_views_fn_scans: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_byte_views_fn_hit",
            ),
            heap_fixpoint_fn_scans: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_heap_fixpoint_fn_hit",
            ),
            heap_post_conv_fn_scans: SyncFnCache::new(
                FN_SCAN_LARGE_MAX_BYTES,
                "daemon.post_o_heap_post_conv_fn_hit",
            ),
            host_str_fn_scans: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_host_str_fn_hit",
            ),
            flat_i64_fn_scans: SyncFnCache::new(
                FN_SCAN_SMALL_MAX_BYTES,
                "daemon.post_o_flat_i64_fn_hit",
            ),
            flat_fields_fn_scans: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_flat_fields_fn_hit",
            ),
            soa_fn_scans: SyncFnCache::new(FN_SCAN_MEDIUM_MAX_BYTES, "daemon.post_o_soa_fn_hit"),
            native_types_fn_scans: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_native_types_fn_hit",
            ),
            react_purity_fn_scans: SyncFnCache::new(
                FN_SCAN_MEDIUM_MAX_BYTES,
                "daemon.post_o_react_memo_fn_hit",
            ),
            react_host_ro_fn_scans: SyncFnCache::new(
                FN_SCAN_SMALL_MAX_BYTES,
                "daemon.post_o_react_memo_fn_hit",
            ),
        }
    }

    pub(crate) fn clear(&self) {
        self.dead_static_once.clear();
        self.promote_symbol_once.clear();
        self.post_o_heap.clear();
        self.native_types.clear();
        self.soa_plan.clear();
        self.fat_region.clear();
        self.install_fat_region.clear();
        self.host_str_region.clear();
        self.utf16_str.clear();
        self.array_identity.clear();
        self.flat_i64.clear();
        self.flat_fields.clear();
        self.field_effects.clear();
        self.field_effects_opt_snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.prune_drops.clear();
        self.react_memo.clear();
        self.pre_o_fn_digests.clear();
        self.universe_by_obj.clear();
        self.universe_by_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.non_fn_closure_digests.clear();
        self.part_post_o_digests.clear();
        self.part_post_abi_digests.clear();
        self.fn_equiv_by_exact.clear();
        self.react_fn_equiv_by_exact.clear();
        self.react_memo_equiv.clear();
        self.react_hookless_targets.clear();
        self.react_program_facts.clear();
        self.react_zero_copy.clear();
        self.react_unbox_plan.clear();
        self.react_unbox_fn.clear();
        self.react_scopes_fn.clear();
        self.react_callbacks_fn.clear();
        self.react_keyed.clear();
        self.field_effects_opt.clear();
        self.field_effects_local_scans.clear();
        self.field_effects_immut_scans.clear();
        self.prune_drops_fn_meta.clear();
        self.byte_views_fn_scans.clear();
        self.heap_fixpoint_fn_scans.clear();
        self.heap_post_conv_fn_scans.clear();
        self.host_str_fn_scans.clear();
        self.flat_i64_fn_scans.clear();
        self.flat_fields_fn_scans.clear();
        self.soa_fn_scans.clear();
        self.native_types_fn_scans.clear();
        self.react_purity_fn_scans.clear();
        self.react_host_ro_fn_scans.clear();
    }

    /// Returns the total estimated resident bytes across all 47 post-Phase-O sub-caches so
    /// `LinkCaches::enforce_global_memory_budget` tracks and bounds `post_o_b1` accurately.
    pub(crate) fn estimated_bytes(&self) -> usize {
        let mut total = 0usize;
        let add = |acc: &mut usize, w: usize| {
            *acc = acc.saturating_add(w);
        };
        add(&mut total, self.dead_static_once.total_bytes());
        add(&mut total, self.promote_symbol_once.total_bytes());
        add(&mut total, self.post_o_heap.total_bytes());
        add(&mut total, self.native_types.total_bytes());
        add(&mut total, self.soa_plan.total_bytes());
        add(&mut total, self.fat_region.total_bytes());
        add(&mut total, self.install_fat_region.total_bytes());
        add(&mut total, self.host_str_region.total_bytes());
        add(&mut total, self.utf16_str.total_bytes());
        add(&mut total, self.array_identity.total_bytes());
        add(&mut total, self.flat_i64.total_bytes());
        add(&mut total, self.flat_fields.total_bytes());
        add(&mut total, self.field_effects.total_bytes());
        add(
            &mut total,
            self.field_effects_opt_snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_bytes(),
        );
        add(&mut total, self.prune_drops.total_bytes());
        add(&mut total, self.react_memo.total_bytes());
        add(&mut total, self.pre_o_fn_digests.total_bytes());
        add(&mut total, self.universe_by_obj.total_bytes());
        add(
            &mut total,
            self.universe_by_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .estimated_bytes(),
        );
        add(&mut total, self.non_fn_closure_digests.total_bytes());
        add(&mut total, self.part_post_o_digests.total_bytes());
        add(&mut total, self.part_post_abi_digests.total_bytes());
        add(&mut total, self.fn_equiv_by_exact.total_bytes());
        add(&mut total, self.react_fn_equiv_by_exact.total_bytes());
        add(&mut total, self.react_memo_equiv.total_bytes());
        add(&mut total, self.react_hookless_targets.total_bytes());
        add(&mut total, self.react_program_facts.total_bytes());
        add(&mut total, self.react_zero_copy.total_bytes());
        add(&mut total, self.react_unbox_plan.total_bytes());
        add(&mut total, self.react_unbox_fn.total_bytes());
        add(&mut total, self.react_scopes_fn.total_bytes());
        add(&mut total, self.react_callbacks_fn.total_bytes());
        add(&mut total, self.react_keyed.total_bytes());
        add(&mut total, self.field_effects_opt.total_bytes());
        add(&mut total, self.field_effects_local_scans.total_bytes());
        add(&mut total, self.field_effects_immut_scans.total_bytes());
        add(&mut total, self.prune_drops_fn_meta.total_bytes());
        add(&mut total, self.byte_views_fn_scans.total_bytes());
        add(&mut total, self.heap_fixpoint_fn_scans.total_bytes());
        add(&mut total, self.heap_post_conv_fn_scans.total_bytes());
        add(&mut total, self.host_str_fn_scans.total_bytes());
        add(&mut total, self.flat_i64_fn_scans.total_bytes());
        add(&mut total, self.flat_fields_fn_scans.total_bytes());
        add(&mut total, self.soa_fn_scans.total_bytes());
        add(&mut total, self.native_types_fn_scans.total_bytes());
        add(&mut total, self.react_purity_fn_scans.total_bytes());
        add(&mut total, self.react_host_ro_fn_scans.total_bytes());
        total
    }

    /// Deterministically trims sub-caches in LRU order until `self.estimated_bytes() <= target_bytes`,
    /// returning the estimated bytes freed.
    pub(crate) fn trim_to_bytes(&self, target_bytes: usize) -> usize {
        let before = self.estimated_bytes();
        let mut excess = before.saturating_sub(target_bytes);
        if excess == 0 {
            return 0;
        }
        let mut freed_total = 0usize;
        let mut step = |cur: usize, trim: &dyn Fn(usize) -> usize| {
            if excess == 0 || cur == 0 {
                return;
            }
            let freed = trim(cur.saturating_sub(excess));
            excess = excess.saturating_sub(freed);
            freed_total = freed_total.saturating_add(freed);
        };

        // Heavy whole-program body/heap snapshots first, then React/per-fn scans, then digest indices.
        step(self.install_fat_region.total_bytes(), &|t| {
            self.install_fat_region.trim_to_bytes(t)
        });
        step(self.native_types.total_bytes(), &|t| {
            self.native_types.trim_to_bytes(t)
        });
        step(self.post_o_heap.total_bytes(), &|t| {
            self.post_o_heap.trim_to_bytes(t)
        });
        let fe_opt_cur = self
            .field_effects_opt_snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_bytes();
        step(fe_opt_cur, &|t| {
            self.field_effects_opt_snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .evict_to_bytes(t)
        });
        step(self.field_effects.total_bytes(), &|t| {
            self.field_effects.trim_to_bytes(t)
        });
        step(self.react_memo.total_bytes(), &|t| {
            self.react_memo.trim_to_bytes(t)
        });
        step(self.react_memo_equiv.total_bytes(), &|t| {
            self.react_memo_equiv.trim_to_bytes(t)
        });
        step(self.react_program_facts.total_bytes(), &|t| {
            self.react_program_facts.trim_to_bytes(t)
        });
        step(self.react_scopes_fn.total_bytes(), &|t| {
            self.react_scopes_fn.trim_to_bytes(t)
        });
        step(self.react_callbacks_fn.total_bytes(), &|t| {
            self.react_callbacks_fn.trim_to_bytes(t)
        });
        step(self.react_keyed.total_bytes(), &|t| {
            self.react_keyed.trim_to_bytes(t)
        });
        step(self.react_zero_copy.total_bytes(), &|t| {
            self.react_zero_copy.trim_to_bytes(t)
        });
        step(self.react_unbox_fn.total_bytes(), &|t| {
            self.react_unbox_fn.trim_to_bytes(t)
        });
        step(self.react_unbox_plan.total_bytes(), &|t| {
            self.react_unbox_plan.trim_to_bytes(t)
        });
        step(self.react_hookless_targets.total_bytes(), &|t| {
            self.react_hookless_targets.trim_to_bytes(t)
        });
        step(self.react_purity_fn_scans.total_bytes(), &|t| {
            self.react_purity_fn_scans.trim_to_bytes(t)
        });
        step(self.react_host_ro_fn_scans.total_bytes(), &|t| {
            self.react_host_ro_fn_scans.trim_to_bytes(t)
        });
        step(self.heap_post_conv_fn_scans.total_bytes(), &|t| {
            self.heap_post_conv_fn_scans.trim_to_bytes(t)
        });
        step(self.heap_fixpoint_fn_scans.total_bytes(), &|t| {
            self.heap_fixpoint_fn_scans.trim_to_bytes(t)
        });
        step(self.byte_views_fn_scans.total_bytes(), &|t| {
            self.byte_views_fn_scans.trim_to_bytes(t)
        });
        step(self.field_effects_opt.total_bytes(), &|t| {
            self.field_effects_opt.trim_to_bytes(t)
        });
        step(self.field_effects_local_scans.total_bytes(), &|t| {
            self.field_effects_local_scans.trim_to_bytes(t)
        });
        step(self.field_effects_immut_scans.total_bytes(), &|t| {
            self.field_effects_immut_scans.trim_to_bytes(t)
        });
        step(self.native_types_fn_scans.total_bytes(), &|t| {
            self.native_types_fn_scans.trim_to_bytes(t)
        });
        step(self.soa_fn_scans.total_bytes(), &|t| {
            self.soa_fn_scans.trim_to_bytes(t)
        });
        step(self.flat_fields_fn_scans.total_bytes(), &|t| {
            self.flat_fields_fn_scans.trim_to_bytes(t)
        });
        step(self.flat_i64_fn_scans.total_bytes(), &|t| {
            self.flat_i64_fn_scans.trim_to_bytes(t)
        });
        step(self.host_str_fn_scans.total_bytes(), &|t| {
            self.host_str_fn_scans.trim_to_bytes(t)
        });
        step(self.prune_drops_fn_meta.total_bytes(), &|t| {
            self.prune_drops_fn_meta.trim_to_bytes(t)
        });
        step(self.dead_static_once.total_bytes(), &|t| {
            self.dead_static_once.trim_to_bytes(t)
        });
        step(self.promote_symbol_once.total_bytes(), &|t| {
            self.promote_symbol_once.trim_to_bytes(t)
        });
        step(self.soa_plan.total_bytes(), &|t| {
            self.soa_plan.trim_to_bytes(t)
        });
        step(self.fat_region.total_bytes(), &|t| {
            self.fat_region.trim_to_bytes(t)
        });
        step(self.host_str_region.total_bytes(), &|t| {
            self.host_str_region.trim_to_bytes(t)
        });
        step(self.utf16_str.total_bytes(), &|t| {
            self.utf16_str.trim_to_bytes(t)
        });
        step(self.array_identity.total_bytes(), &|t| {
            self.array_identity.trim_to_bytes(t)
        });
        step(self.flat_i64.total_bytes(), &|t| {
            self.flat_i64.trim_to_bytes(t)
        });
        step(self.flat_fields.total_bytes(), &|t| {
            self.flat_fields.trim_to_bytes(t)
        });
        step(self.prune_drops.total_bytes(), &|t| {
            self.prune_drops.trim_to_bytes(t)
        });
        step(self.part_post_abi_digests.total_bytes(), &|t| {
            self.part_post_abi_digests.trim_to_bytes(t)
        });
        step(self.part_post_o_digests.total_bytes(), &|t| {
            self.part_post_o_digests.trim_to_bytes(t)
        });
        step(self.pre_o_fn_digests.total_bytes(), &|t| {
            self.pre_o_fn_digests.trim_to_bytes(t)
        });
        step(self.fn_equiv_by_exact.total_bytes(), &|t| {
            self.fn_equiv_by_exact.trim_to_bytes(t)
        });
        step(self.react_fn_equiv_by_exact.total_bytes(), &|t| {
            self.react_fn_equiv_by_exact.trim_to_bytes(t)
        });
        step(self.non_fn_closure_digests.total_bytes(), &|t| {
            self.non_fn_closure_digests.trim_to_bytes(t)
        });
        step(self.universe_by_obj.total_bytes(), &|t| {
            self.universe_by_obj.trim_to_bytes(t)
        });
        let uarc_cur = self
            .universe_by_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .estimated_bytes();
        step(uarc_cur, &|t| {
            self.universe_by_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .trim_to_bytes(t)
        });
        freed_total
    }

    // --- Snapshot probes & inserts ---

    pub(crate) fn probe_post_o_heap(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<CachedPostOHeapResult> {
        self.post_o_heap.probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_post_o_heap(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: CachedPostOHeapResult,
    ) {
        let weight = 64 * 1024
            + value
                .post_o_str_prov
                .as_ref()
                .map_or(0, |p| p.summaries.len().saturating_mul(256));
        self.post_o_heap
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_native_types(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        mut binding_for_ssa: impl FnMut(&JsName, &VerifiedFunc<PreAbi>) -> Option<Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<Arc<ReprOutcome>> {
        let entry =
            self.native_types
                .probe_validated(env_digest, cur_exact, compute_equiv, |entry| {
                    entry.ssa_body_binding_hashes.len() == entry.outcome.ssa_bodies.len()
                        && entry.outcome.ssa_bodies.iter().all(|(name, ssa_func)| {
                            let Some(&expected) = entry.ssa_body_binding_hashes.get(name) else {
                                return false;
                            };
                            binding_for_ssa(name, ssa_func) == Some(expected)
                        })
                        && entry
                            .exact_body_dep_hashes
                            .iter()
                            .all(|(name, expected)| cur_exact.get(name).copied() == *expected)
                })?;
        Some(entry.outcome)
    }

    pub(crate) fn insert_native_types(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        mut binding_for_ssa: impl FnMut(&JsName, &VerifiedFunc<PreAbi>) -> Option<Hash128>,
        value: Arc<ReprOutcome>,
    ) {
        let ssa_body_binding_hashes: Option<BTreeMap<JsName, Hash128>> = value
            .ssa_bodies
            .iter()
            .map(|(name, ssa_func)| binding_for_ssa(name, ssa_func).map(|h| (name.clone(), h)))
            .collect();
        let Some(ssa_body_binding_hashes) = ssa_body_binding_hashes else {
            return;
        };
        let mut exact_body_dep_hashes: BTreeMap<JsName, Option<Hash128>> = BTreeMap::new();
        for name in value
            .bodies
            .keys()
            .chain(value.map_inline_ops.keys())
            .chain(value.rc_cell_ops.keys())
            .chain(value.exact_body_deps.iter())
        {
            exact_body_dep_hashes
                .entry(name.clone())
                .or_insert_with(|| fn_exact.get(name).copied());
        }
        let weight = 32 * 1024
            + value.bodies.len().saturating_mul(1024)
            + value.ssa_bodies.len().saturating_mul(2048)
            + exact_body_dep_hashes.len().saturating_mul(64);
        self.native_types.insert(
            env_digest,
            fn_exact,
            Some(fn_equiv),
            CachedNativeTypesOutcome {
                outcome: value,
                ssa_body_binding_hashes,
                exact_body_dep_hashes,
            },
            weight,
        );
    }

    pub(crate) fn probe_soa_plan(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<SoaPlan> {
        self.soa_plan.probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_soa_plan(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: SoaPlan,
    ) {
        let weight = 16 * 1024 + value.layouts().len().saturating_mul(1024);
        self.soa_plan
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_fat_region(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<FatStrRegion> {
        self.fat_region.probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_fat_region(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: FatStrRegion,
    ) {
        self.fat_region
            .insert(env_digest, fn_exact, Some(fn_equiv), value, 32 * 1024);
    }

    pub(crate) fn probe_install_fat_region(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        mut local_raw_for_fn: impl FnMut(&JsName) -> Option<Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<Arc<CachedInstallFatRegion>> {
        self.install_fat_region
            .probe_validated(env_digest, cur_exact, compute_equiv, |entry| {
                let cloned_ok = entry
                    .cloned_source_local_raw_hashes
                    .iter()
                    .all(|(name, &hash)| local_raw_for_fn(name) == Some(hash));
                if !cloned_ok {
                    return false;
                }
                if entry.can_replay_edited_fat_only {
                    true
                } else {
                    entry
                        .pre_install_fn_local_raw
                        .iter()
                        .all(|(name, &hash)| local_raw_for_fn(name) == Some(hash))
                }
            })
    }

    pub(crate) fn insert_install_fat_region(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: Arc<CachedInstallFatRegion>,
    ) {
        let weight = 32 * 1024
            + value
                .added_funcs
                .values()
                .map(|vf| estimate_func_bytes(vf.as_func()))
                .sum::<usize>()
            + value
                .modified_existing_funcs
                .values()
                .map(|(_, vf)| estimate_func_bytes(vf.as_func()))
                .sum::<usize>()
            + value.added_table_items.len().saturating_mul(512)
            + value.added_repr_bodies.len().saturating_mul(512);
        self.install_fat_region
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn get_fe_opt_snapshot(
        &self,
        env_digest: Hash128,
    ) -> Option<Arc<CachedFieldEffectsOptSnapshot>> {
        let hit = self
            .field_effects_opt_snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&env_digest)
            .cloned();
        if hit.is_some() {
            record_daemon_profile_hit("daemon.post_o_fe_opt_hit");
        }
        hit
    }

    pub(crate) fn insert_fe_opt_snapshot(
        &self,
        env_digest: Hash128,
        snapshot: Arc<CachedFieldEffectsOptSnapshot>,
    ) {
        let weight = 8 * 1024
            + snapshot.fn_local_raw_hashes.len().saturating_mul(64)
            + snapshot
                .modified_funcs
                .values()
                .map(|(vf, _)| estimate_func_bytes(vf.as_func()))
                .sum::<usize>()
            + snapshot.unchanged_nonzero_stats.len().saturating_mul(128);
        self.field_effects_opt_snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(env_digest, snapshot, weight);
    }

    pub(crate) fn get_pre_o_fn_digests_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedPreOFnDigest>> {
        self.pre_o_fn_digests.get_batch(keys)
    }

    pub(crate) fn insert_pre_o_fn_digests_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedPreOFnDigest)>,
    ) {
        self.pre_o_fn_digests
            .insert_batch(entries.into_iter().map(|(k, v)| (k, v, 64)));
    }

    fn get_universe_by_obj(&self, key: Hash128) -> Option<UniverseTypeTable> {
        self.universe_by_obj.get_single(key)
    }

    fn insert_universe_by_obj(&self, key: Hash128, universe: UniverseTypeTable) {
        let weight = 256 + universe.entries.len().saturating_mul(32);
        self.universe_by_obj.insert_single(key, universe, weight);
    }

    fn get_universe_by_arc(
        &self,
        arc: &Arc<Interns>,
    ) -> Option<(UniverseTypeTable, Option<Hash128>)> {
        let hit = self
            .universe_by_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(arc);
        if hit.is_some() {
            record_daemon_profile_hit("daemon.post_o_universe_hit");
        }
        hit
    }

    fn insert_universe_by_arc(
        &self,
        arc: Arc<Interns>,
        universe: UniverseTypeTable,
        raw_ins: Option<Hash128>,
    ) {
        self.universe_by_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(arc, universe, raw_ins);
    }

    fn get_non_fn_closure_digests_batch(&self, keys: &[Hash128]) -> Vec<Option<Hash128>> {
        self.non_fn_closure_digests.get_batch(keys)
    }

    fn insert_non_fn_closure_digests_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Hash128)>,
    ) {
        self.non_fn_closure_digests
            .insert_batch(entries.into_iter().map(|(k, v)| (k, v, 64)));
    }

    pub(crate) fn get_part_post_o_digests_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedPartitionStageDigests>>> {
        self.part_post_o_digests.get_batch(keys)
    }

    pub(crate) fn insert_part_post_o_digests(
        &self,
        key: Hash128,
        value: Arc<CachedPartitionStageDigests>,
    ) {
        let weight = 4 * 1024
            + value.fns.len().saturating_mul(128)
            + value
                .universes
                .iter()
                .map(|u| u.entries.len().saturating_mul(32))
                .sum::<usize>();
        self.part_post_o_digests.insert_single(key, value, weight);
    }

    pub(crate) fn get_part_post_abi_digests_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedPartitionPostAbiDigests>>> {
        self.part_post_abi_digests.get_batch(keys)
    }

    pub(crate) fn insert_part_post_abi_digests(
        &self,
        key: Hash128,
        value: Arc<CachedPartitionPostAbiDigests>,
    ) {
        let weight = 2 * 1024
            + value.fns.len().saturating_mul(128)
            + value.expected_flat.len().saturating_mul(128);
        self.part_post_abi_digests.insert_single(key, value, weight);
    }

    pub(crate) fn probe_host_str_region(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<HostStrRegion> {
        self.host_str_region
            .probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_host_str_region(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: HostStrRegion,
    ) {
        let weight = match &value {
            HostStrRegion::Disabled | HostStrRegion::WholeProgram => 4 * 1024,
            HostStrRegion::Partitioned(active) => {
                8 * 1024
                    + active.host_items.len().saturating_mul(64)
                    + active.h2b_adapters.len().saturating_mul(128)
            }
        };
        self.host_str_region
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_utf16_str(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<Utf16StrPlan> {
        self.utf16_str.probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_utf16_str(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: Utf16StrPlan,
    ) {
        let weight = 4 * 1024 + value.reachable.len().saturating_mul(64);
        self.utf16_str
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_array_identity(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<Arc<CachedArrayIdentityResult>> {
        self.array_identity
            .probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_array_identity(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: Arc<CachedArrayIdentityResult>,
    ) {
        let weight = 8 * 1024
            + value
                .id_free
                .len()
                .saturating_add(value.windowed.len())
                .saturating_mul(64);
        self.array_identity
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_flat_i64(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<FlatI64ArrayPlan> {
        self.flat_i64.probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_flat_i64(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: FlatI64ArrayPlan,
    ) {
        self.flat_i64
            .insert(env_digest, fn_exact, Some(fn_equiv), value, 8 * 1024);
    }

    pub(crate) fn probe_flat_fields(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<FlatFieldsPlan> {
        self.flat_fields.probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_flat_fields(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: FlatFieldsPlan,
    ) {
        self.flat_fields
            .insert(env_digest, fn_exact, Some(fn_equiv), value, 16 * 1024);
    }

    pub(crate) fn probe_field_effects(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<Arc<FieldEffects>> {
        self.field_effects
            .probe(env_digest, cur_exact, compute_equiv)
    }

    pub(crate) fn insert_field_effects(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: Arc<FieldEffects>,
    ) {
        let weight = 16 * 1024 + value.fn_effects.len().saturating_mul(128);
        self.field_effects
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_dead_static_once(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        mut local_raw_for_fn: impl FnMut(&JsName) -> Option<Hash128>,
        mut output_binding_for_fn: impl FnMut(&JsName, &Func) -> Option<Hash128>,
        compute_equiv_dso: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<CachedDeadStaticOnceResult> {
        self.dead_static_once
            .probe_validated(env_digest, cur_exact, compute_equiv_dso, |entry| {
                entry.touched_input_local_raw_hashes.len() == entry.modified_funcs.len()
                    && entry.touched_output_binding_hashes.len() == entry.modified_funcs.len()
                    && entry.modified_funcs.iter().all(|(name, vf)| {
                        let Some(&expected_local_raw) =
                            entry.touched_input_local_raw_hashes.get(name)
                        else {
                            return false;
                        };
                        let Some(&expected_binding) = entry.touched_output_binding_hashes.get(name)
                        else {
                            return false;
                        };
                        local_raw_for_fn(name) == Some(expected_local_raw)
                            && output_binding_for_fn(name, vf.as_func()) == Some(expected_binding)
                    })
            })
    }

    pub(crate) fn insert_dead_static_once(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: CachedDeadStaticOnceResult,
    ) {
        let weight = 8 * 1024
            + value
                .modified_funcs
                .values()
                .map(|vf| estimate_func_bytes(vf.as_func()))
                .sum::<usize>()
            + value.touched_output_binding_hashes.len().saturating_mul(32);
        self.dead_static_once
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_promote_symbol_once(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        validate: impl FnOnce(&CachedPromoteSymbolOnceResult) -> bool,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<CachedPromoteSymbolOnceResult> {
        self.promote_symbol_once
            .probe_validated(env_digest, cur_exact, compute_equiv, validate)
    }

    pub(crate) fn insert_promote_symbol_once(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: CachedPromoteSymbolOnceResult,
    ) {
        let weight = 8 * 1024
            + value
                .modified_funcs
                .values()
                .map(|(vf, ins, _)| {
                    estimate_func_bytes(vf.as_func()) + if ins.is_some() { 4096 } else { 0 }
                })
                .sum::<usize>();
        self.promote_symbol_once
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_prune_drops(
        &self,
        env_digest: Hash128,
        cur_exact: &BTreeMap<JsName, Hash128>,
        mut local_raw_for_fn: impl FnMut(&JsName) -> Option<Hash128>,
        compute_equiv: impl FnMut(&JsName) -> Option<Hash128>,
    ) -> Option<CachedPruneDropsResult> {
        self.prune_drops
            .probe_validated(env_digest, cur_exact, compute_equiv, |entry| {
                entry
                    .touched_input_local_raw_hashes
                    .iter()
                    .all(|(name, &hash)| local_raw_for_fn(name) == Some(hash))
            })
    }

    pub(crate) fn insert_prune_drops(
        &self,
        env_digest: Hash128,
        fn_exact: Arc<BTreeMap<JsName, Hash128>>,
        fn_equiv: Arc<BTreeMap<JsName, Hash128>>,
        value: CachedPruneDropsResult,
    ) {
        let weight = 8 * 1024
            + value
                .modified_funcs
                .values()
                .map(|vf| estimate_func_bytes(vf.as_func()))
                .sum::<usize>();
        self.prune_drops
            .insert(env_digest, fn_exact, Some(fn_equiv), value, weight);
    }

    pub(crate) fn probe_react_memo_exact(
        &self,
        env_digest: Hash128,
        cur_raw: &BTreeMap<JsName, Hash128>,
    ) -> Option<CachedReactMemoResult> {
        self.react_memo.probe_exact(env_digest, cur_raw)
    }

    pub(crate) fn insert_react_memo_exact(
        &self,
        env_digest: Hash128,
        fn_raw: Arc<BTreeMap<JsName, Hash128>>,
        value: CachedReactMemoResult,
    ) {
        let weight = 16 * 1024 + value.modified_funcs.len().saturating_mul(8192);
        self.react_memo
            .insert(env_digest, fn_raw, None, value, weight);
    }

    pub(crate) fn get_react_memo_equiv(
        &self,
        key: Hash128,
    ) -> Option<Arc<CachedReactMemoEquivResult>> {
        self.react_memo_equiv.get_single(key)
    }

    pub(crate) fn insert_react_memo_equiv(
        &self,
        key: Hash128,
        value: Arc<CachedReactMemoEquivResult>,
    ) {
        let weight = 16 * 1024
            + value.modified_funcs.len().saturating_mul(8192)
            + value.modified_origins.len().saturating_mul(512);
        self.react_memo_equiv.insert_single(key, value, weight);
    }

    pub(crate) fn get_react_hookless_targets(&self, key: Hash128) -> Option<Arc<Vec<JsName>>> {
        self.react_hookless_targets.get_single(key)
    }

    pub(crate) fn insert_react_hookless_targets(&self, key: Hash128, targets: Arc<Vec<JsName>>) {
        let weight = 1024 + targets.len().saturating_mul(64);
        self.react_hookless_targets
            .insert_single(key, targets, weight);
    }

    // --- Per-function Layer-2 batch/single cache accessors ---

    pub(crate) fn get_fe_opt_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<FieldEffectsOptDecision>> {
        self.field_effects_opt.get_batch(keys)
    }

    pub(crate) fn insert_fe_opt_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, FieldEffectsOptDecision)>,
    ) {
        self.field_effects_opt
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match &v {
                    FieldEffectsOptDecision::Unchanged(_) => 128,
                    FieldEffectsOptDecision::Changed { func, .. } => {
                        estimate_func_bytes(func.as_func())
                    }
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_fe_local_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedFieldEffectsLocalScan>>> {
        self.field_effects_local_scans.get_batch(keys)
    }

    pub(crate) fn insert_fe_local_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedFieldEffectsLocalScan>)>,
    ) {
        self.field_effects_local_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = 128 + v.callees.len().saturating_mul(64);
                (k, v, w)
            }));
    }

    pub(crate) fn get_fe_immut_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedFieldEffectsImmutScan>>> {
        self.field_effects_immut_scans.get_batch(keys)
    }

    pub(crate) fn insert_fe_immut_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedFieldEffectsImmutScan>)>,
    ) {
        self.field_effects_immut_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match v.as_ref() {
                    CachedFieldEffectsImmutScan::FailClosed(_) => 128,
                    CachedFieldEffectsImmutScan::Ok(a) => {
                        128 + (a.directly_mutated_fields.len()
                            + a.type_overwritten_via_ref.len()
                            + a.stored_field_val_types.len()
                            + a.type_mutated_internally.len())
                        .saturating_mul(24)
                    }
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_prune_drops_meta_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<PruneDropsFnMeta>> {
        self.prune_drops_fn_meta.get_batch(keys)
    }

    pub(crate) fn insert_prune_drops_meta_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, PruneDropsFnMeta)>,
    ) {
        self.prune_drops_fn_meta
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = 96 + v.direct_drop_targets.len().saturating_mul(64);
                (k, v, w)
            }));
    }

    pub(crate) fn get_byte_views_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedDelta<(ByteViewHazard, RawAllocFnSummary)>>> {
        self.byte_views_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_byte_views_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedDelta<(ByteViewHazard, RawAllocFnSummary)>)>,
    ) {
        self.byte_views_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match &v {
                    CachedDelta::Empty => 32,
                    CachedDelta::NonEmpty(arc) => 128 + arc.1.call_sites.len().saturating_mul(64),
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_heap_fixpoint_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedHeapFixpointFnScan>>> {
        self.heap_fixpoint_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_heap_fixpoint_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedHeapFixpointFnScan>)>,
    ) {
        self.heap_fixpoint_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = 256
                    + v.addr_taken_items.len().saturating_mul(64)
                    + v.rc_retyped_types.len().saturating_mul(24);
                (k, v, w)
            }));
    }

    pub(crate) fn get_heap_post_conv_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<CachedHeapPostConvFnScan>>> {
        self.heap_post_conv_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_heap_post_conv_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<CachedHeapPostConvFnScan>)>,
    ) {
        self.heap_post_conv_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = 512 + v.unboxed_box_candidates.len().saturating_mul(64);
                (k, v, w)
            }));
    }

    pub(crate) fn get_host_str_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<Arc<HostStrFuncScan>>> {
        self.host_str_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_host_str_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Arc<HostStrFuncScan>)>,
    ) {
        self.host_str_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| (k, v, 512)));
    }

    pub(crate) fn get_flat_i64_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedDelta<FlatI64FnAuditDelta>>> {
        self.flat_i64_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_flat_i64_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedDelta<FlatI64FnAuditDelta>)>,
    ) {
        self.flat_i64_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match &v {
                    CachedDelta::Empty => 32,
                    CachedDelta::NonEmpty(_) => 256,
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_flat_fields_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedDelta<LocalSsaAuditDelta>>> {
        self.flat_fields_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_flat_fields_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedDelta<LocalSsaAuditDelta>)>,
    ) {
        self.flat_fields_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match &v {
                    CachedDelta::Empty => 32,
                    CachedDelta::NonEmpty(_) => 512,
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_soa_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedDelta<CachedDepFnScan<SoaFuncAuditOutcome>>>> {
        self.soa_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_soa_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedDelta<CachedDepFnScan<SoaFuncAuditOutcome>>)>,
    ) {
        self.soa_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match &v {
                    CachedDelta::Empty => 32,
                    CachedDelta::NonEmpty(arc) => 256 + arc.dep_callees.len().saturating_mul(64),
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_native_types_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedDelta<CachedDepFnScan<NativeTypesFnAudit>>>> {
        self.native_types_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_native_types_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedDelta<CachedDepFnScan<NativeTypesFnAudit>>)>,
    ) {
        self.native_types_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match &v {
                    CachedDelta::Empty => 32,
                    CachedDelta::NonEmpty(arc) => 256 + arc.dep_callees.len().saturating_mul(64),
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_react_purity_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedReactPurityFnScan>> {
        self.react_purity_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_react_purity_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedReactPurityFnScan)>,
    ) {
        self.react_purity_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| (k, v, 256)));
    }

    pub(crate) fn get_react_host_ro_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedReactHostRoFnScan>> {
        self.react_host_ro_fn_scans.get_batch(keys)
    }

    pub(crate) fn insert_react_host_ro_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedReactHostRoFnScan)>,
    ) {
        self.react_host_ro_fn_scans
            .insert_batch(entries.into_iter().map(|(k, v)| (k, v, 256)));
    }

    pub(crate) fn get_fn_equiv_batch(&self, keys: &[Hash128]) -> Vec<Option<Hash128>> {
        self.fn_equiv_by_exact.get_batch(keys)
    }

    pub(crate) fn insert_fn_equiv_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Hash128)>,
    ) {
        self.fn_equiv_by_exact
            .insert_batch(entries.into_iter().map(|(k, v)| (k, v, 64)));
    }

    pub(crate) fn get_react_fn_equiv_batch(&self, keys: &[Hash128]) -> Vec<Option<Hash128>> {
        self.react_fn_equiv_by_exact.get_batch(keys)
    }

    pub(crate) fn insert_react_fn_equiv_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, Hash128)>,
    ) {
        self.react_fn_equiv_by_exact
            .insert_batch(entries.into_iter().map(|(k, v)| (k, v, 64)));
    }

    pub(crate) fn get_react_program_facts(&self, key: Hash128) -> Option<Arc<ProgramReactFacts>> {
        self.react_program_facts.get_single(key)
    }

    pub(crate) fn insert_react_program_facts(&self, key: Hash128, facts: Arc<ProgramReactFacts>) {
        let weight = facts.approx_bytes();
        self.react_program_facts.insert_single(key, facts, weight);
    }

    pub(crate) fn get_react_zero_copy(
        &self,
        key: Hash128,
    ) -> Option<Arc<CachedReactZeroCopyResult>> {
        self.react_zero_copy.get_single(key)
    }

    pub(crate) fn insert_react_zero_copy(
        &self,
        key: Hash128,
        result: Arc<CachedReactZeroCopyResult>,
    ) {
        let weight = 8 * 1024 + result.modified_funcs.len().saturating_mul(8192);
        self.react_zero_copy.insert_single(key, result, weight);
    }

    pub(crate) fn get_react_unbox_plan(&self, key: Hash128) -> Option<Arc<UnboxScalarPhase1Plan>> {
        self.react_unbox_plan.get_single(key)
    }

    pub(crate) fn insert_react_unbox_plan(&self, key: Hash128, plan: Arc<UnboxScalarPhase1Plan>) {
        self.react_unbox_plan.insert_single(key, plan, 8 * 1024);
    }

    pub(crate) fn get_react_unbox_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedReactUnboxFnResult>> {
        self.react_unbox_fn.get_batch(keys)
    }

    pub(crate) fn insert_react_unbox_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedReactUnboxFnResult)>,
    ) {
        self.react_unbox_fn
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match &v {
                    CachedReactUnboxFnResult::NoSites | CachedReactUnboxFnResult::Failed => 64,
                    CachedReactUnboxFnResult::Rewritten { func, .. } => {
                        estimate_func_bytes(func.as_func()) + 2048
                    }
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_react_scopes_fn(&self, key: Hash128) -> Option<CachedReactScopeResult> {
        self.react_scopes_fn.get_single(key)
    }

    pub(crate) fn insert_react_scopes_fn(&self, key: Hash128, value: CachedReactScopeResult) {
        let w = match &value {
            CachedReactScopeResult::Unchanged => 64,
            CachedReactScopeResult::Modified { func, .. } => {
                estimate_func_bytes(func.as_func()) + 2048
            }
        };
        self.react_scopes_fn.insert_single(key, value, w);
    }

    pub(crate) fn get_react_callbacks_fn_batch(
        &self,
        keys: &[Hash128],
    ) -> Vec<Option<CachedReactCallbackResult>> {
        self.react_callbacks_fn.get_batch(keys)
    }

    pub(crate) fn insert_react_callbacks_fn_batch(
        &self,
        entries: impl IntoIterator<Item = (Hash128, CachedReactCallbackResult)>,
    ) {
        self.react_callbacks_fn
            .insert_batch(entries.into_iter().map(|(k, v)| {
                let w = match &v {
                    CachedReactCallbackResult::Unchanged => 64,
                    CachedReactCallbackResult::Modified { func, .. } => {
                        estimate_func_bytes(func.as_func()) + 2048
                    }
                };
                (k, v, w)
            }));
    }

    pub(crate) fn get_react_keyed(&self, key: Hash128) -> Option<Arc<CachedReactKeyedResult>> {
        self.react_keyed.get_single(key)
    }

    pub(crate) fn insert_react_keyed(&self, key: Hash128, result: Arc<CachedReactKeyedResult>) {
        let weight = 8 * 1024 + result.modified_funcs.len().saturating_mul(8192);
        self.react_keyed.insert_single(key, result, weight);
    }

    #[cfg(test)]
    pub(crate) fn react_cache_counts(&self) -> (usize, usize) {
        (self.react_program_facts.len(), self.react_scopes_fn.len())
    }
}

fn estimate_func_bytes(func: &Func) -> usize {
    let mut total = std::mem::size_of::<Func>()
        .saturating_add(func.values.len().saturating_mul(24))
        .saturating_add(func.cells.len().saturating_mul(24));
    for blk in &func.blocks {
        total = total
            .saturating_add(64)
            .saturating_add(blk.params.len().saturating_mul(4))
            .saturating_add(blk.op_count().saturating_mul(64));
    }
    total.max(64)
}

// -------------------------------------------------------------------------------------------
// Stage-shared per-function canonical digests (`StageFnDigests`)
// -------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct NonFnUniverseState {
    non_fn_digest: Hash128,
    universes: Vec<UniverseTypeTable>,
    universe_by_item: BTreeMap<JsName, u32>,
    /// Pre-deduplicated indices into `self.universes` referenced by `universe_by_item`.
    used_u_idxs: Vec<u32>,
    /// Non-Fn items that have no `Interns` (e.g. `Synthesized` / missing-in-table) so
    /// [`Self::contains`] is an exact O(log N) membership test for `non_fn_digest`.
    no_interns_items: BTreeSet<JsName>,
}

impl NonFnUniverseState {
    fn contains(&self, name: &JsName) -> bool {
        self.universe_by_item.contains_key(name) || self.no_interns_items.contains(name)
    }

    fn rebuild_used_u_idxs(&mut self) {
        let mut seen = vec![false; self.universes.len()];
        self.used_u_idxs.clear();
        for &u_idx in self.universe_by_item.values() {
            let i = u_idx as usize;
            if let Some(slot) = seen.get_mut(i) {
                if !*slot {
                    *slot = true;
                    self.used_u_idxs.push(u_idx);
                }
            }
        }
    }
}

/// Zero-copy handoff carrying Pre-O's computed non-Fn digest and universe table into Post-O so
/// `compute_post_o_cached` skips re-scanning all non-Fn items in O(1) whenever Phase O only
/// mutated active `Ok` functions and did not change the `Ok`/`Declined`/table key sets.
#[derive(Clone, Debug)]
pub(crate) struct PreONonFnHandoff {
    table_len: usize,
    exact_ok_fns: Arc<BTreeMap<JsName, Hash128>>,
    declined_fns: BTreeSet<JsName>,
    non_fn_state: Arc<NonFnUniverseState>,
    mutated_non_fn: bool,
}

impl PreONonFnHandoff {
    /// Marks the handoff invalidated if `name` is not an active Pre-O `Ok` function, failing
    /// closed whenever any non-Fn or declined table item is mutated before Post-O digests run.
    pub(crate) fn note_table_item_mutated(&mut self, name: &JsName) {
        if !self.exact_ok_fns.contains_key(name) {
            self.mutated_non_fn = true;
        }
    }
}

/// Precomputed per-function canonical exact & raw-ID digests for one stage of `misses.rs`
/// (`PreO`, `PostO`, `PostAbi`), computed in one parallel pass and updated incrementally.
#[derive(Clone, Debug)]
pub(crate) struct StageFnDigests {
    pub(crate) exact: Arc<BTreeMap<JsName, Hash128>>,
    pub(crate) raw_id: Arc<BTreeMap<JsName, Hash128>>,
    /// Function-local raw-ID digest (`exact + origins + raw IDs referenced by this function`,
    /// excluding unrelated strings in a shared CGU `Interns`).
    pub(crate) local_raw_id: Arc<BTreeMap<JsName, Hash128>>,
    pub(crate) non_fn_digest: Hash128,
    /// Per-function canonical digest over ONLY the transitive `TypeId` closure reachable from that
    /// function (plus `sentinel_none` / `err_box_ctor`).
    type_table_by_fn: BTreeMap<JsName, Hash128>,
    /// Deduplicated per-universe canonical `TypeTable` summaries for active `Ok` functions.
    universes: Vec<UniverseTypeTable>,
    /// Maps every active `Ok` function in scope (and any incrementally touched non-Fn item with
    /// `Interns`) to its index in `self.universes`.
    universe_by_item: BTreeMap<JsName, u32>,
    /// Shared non-Fn digest and universe table (handed off O(1) from Pre-O to Post-O via
    /// [`PreONonFnHandoff`]).
    non_fn_state: Arc<NonFnUniverseState>,
    /// Set of `table` items present in `funcs` that are declined (`Err` or missing `Interns`).
    declined_fns: BTreeSet<JsName>,
    /// Link-local strong `Arc<Interns>` -> `(universe_slot, optional raw_ins)` table so incremental
    /// updates and Post-O -> Post-ABI handoff reuse `(u_idx, raw_ins)` in O(1) via `Arc::ptr_eq`
    /// without ever rebuilding `PrehashedInterns` or suffering ABA reuse.
    known_interns_raw: Vec<(Arc<Interns>, u32, Option<Hash128>)>,
    erasable_non_react: BTreeSet<JsName>,
    erasable_react_str: BTreeSet<JsName>,
    react_memo_markers: BTreeSet<JsName>,
    has_raw_ids: bool,
    lazy_equiv: Option<Arc<BTreeMap<JsName, Hash128>>>,
    all_universes_cache: OnceLock<Hash128>,
    live_universes_cache: OnceLock<(Hash128, Hash128)>,
}

#[derive(Clone, Debug)]
struct UniverseTypeTable {
    header_hash: Hash128,
    /// Sorted ascending by `TypeId`: `(ty, canonical_desc_with_spec_hash)`.
    entries: Arc<[(TypeId, Hash128)]>,
    /// Precomputed `hash_type_table_entries(header_hash, entries)` for O(1) 1-universe fast path,
    /// subset fast path, deduplication, and fail-closed conflict fallback.
    full_canon: Hash128,
}

#[inline]
fn exact_as_non_react_equiv(exact: Hash128) -> Hash128 {
    combine_hash(
        b"mires.post_o_cache.equiv_eq_exact.v2\0",
        exact,
        Hash128::default(),
    )
}

#[inline]
fn exact_as_react_equiv(exact: Hash128) -> Hash128 {
    combine_hash(
        b"mires.post_o_cache.react_equiv_eq_exact.v1\0",
        exact,
        Hash128::default(),
    )
}

impl StageFnDigests {
    pub(crate) fn compute<F: Borrow<Func> + Sync>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        scope: Option<&BTreeSet<JsName>>,
    ) -> Self {
        Self::compute_with_opts(table, funcs, scope, true)
    }

    #[cfg(test)]
    pub(crate) fn compute_without_raw<F: Borrow<Func> + Sync>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        scope: Option<&BTreeSet<JsName>>,
    ) -> Self {
        Self::compute_with_opts(table, funcs, scope, false)
    }

    fn compute_with_opts<'a, F: Borrow<Func> + Sync>(
        table: &'a BTreeMap<JsName, LinkItem>,
        funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        scope: Option<&'a BTreeSet<JsName>>,
        need_raw: bool,
    ) -> Self {
        let prehashed_map = compute_unique_prehashed_interns(table, scope, need_raw);

        // Deduplicate identical canonical `TypeTable`s into compact `UniverseTypeTable` slots.
        let mut universes: Vec<UniverseTypeTable> = Vec::with_capacity(prehashed_map.len());
        let mut universe_slot_by_canon: BTreeMap<(Hash128, Hash128), u32> = BTreeMap::new();
        let mut universe_slot_by_key: BTreeMap<InternsKey<'_>, u32> = BTreeMap::new();
        for (&ik, pre) in &prehashed_map {
            let dedup_key = (pre.universe.header_hash, pre.universe.full_canon);
            let slot = *universe_slot_by_canon.entry(dedup_key).or_insert_with(|| {
                let idx = universes.len() as u32;
                universes.push(pre.universe.clone());
                idx
            });
            universe_slot_by_key.insert(ik, slot);
        }

        type StageFnWorkItem<'a> = (
            &'a JsName,
            &'a LinkItem,
            &'a Func,
            &'a Interns,
            &'a PrehashedInterns,
        );
        let mut fn_work: Vec<StageFnWorkItem<'_>> = Vec::with_capacity(funcs.len());
        let mut universe_by_item: BTreeMap<JsName, u32> = BTreeMap::new();
        let mut non_fn_universes: Vec<UniverseTypeTable> = Vec::new();
        let mut non_fn_universe_slot_by_canon: BTreeMap<(Hash128, Hash128), u32> = BTreeMap::new();
        let mut non_fn_universe_by_item: BTreeMap<JsName, u32> = BTreeMap::new();
        let mut non_fn_no_interns: BTreeSet<JsName> = BTreeSet::new();
        let mut declined_fns: BTreeSet<JsName> = BTreeSet::new();
        let mut known_interns_raw: Vec<(Arc<Interns>, u32, Option<Hash128>)> = Vec::new();
        let mut registered_iks: BTreeSet<InternsKey<'_>> = BTreeSet::new();
        let mut non_fn_entries: Vec<NonFnWorkEntry<'a>> = Vec::new();

        let mut visit_item = |k: &'a JsName, item_opt: Option<&'a LinkItem>| {
            let Some(item) = item_opt else {
                non_fn_no_interns.insert(k.clone());
                non_fn_entries.push(NonFnWorkEntry {
                    name: k,
                    item: None,
                    had_declined_func: false,
                    u_full_canon: None,
                });
                return;
            };
            let fn_entry = funcs.get(k);
            if let Some(interns) = item.jir.interns() {
                let ik = InternsKey::of(interns);
                if let Some(&u_idx) = universe_slot_by_key.get(&ik) {
                    if registered_iks.insert(ik) {
                        if let Some(arc) = extract_linked_interns_arc(item) {
                            let raw_opt = need_raw.then(|| prehashed_map[&ik].raw_ins);
                            register_known_interns(&mut known_interns_raw, arc, u_idx, raw_opt);
                        }
                    }
                    if let (Some(Ok(f)), Some(pre)) = (fn_entry, prehashed_map.get(&ik)) {
                        universe_by_item.insert(k.clone(), u_idx);
                        fn_work.push((k, item, f.borrow(), interns, pre));
                        return;
                    }
                    let u = &universes[u_idx as usize];
                    let nf_slot = *non_fn_universe_slot_by_canon
                        .entry((u.header_hash, u.full_canon))
                        .or_insert_with(|| {
                            let idx = non_fn_universes.len() as u32;
                            non_fn_universes.push(u.clone());
                            idx
                        });
                    non_fn_universe_by_item.insert(k.clone(), nf_slot);
                    if fn_entry.is_some() {
                        declined_fns.insert(k.clone());
                    }
                    non_fn_entries.push(NonFnWorkEntry {
                        name: k,
                        item: Some(item),
                        had_declined_func: fn_entry.is_some(),
                        u_full_canon: Some(u.full_canon),
                    });
                    return;
                }
            }
            non_fn_no_interns.insert(k.clone());
            if fn_entry.is_some() {
                declined_fns.insert(k.clone());
            }
            non_fn_entries.push(NonFnWorkEntry {
                name: k,
                item: Some(item),
                had_declined_func: fn_entry.is_some(),
                u_full_canon: None,
            });
        };

        if let Some(live) = scope {
            for name in live {
                if let Some((k, item)) = table.get_key_value(name) {
                    visit_item(k, Some(item));
                } else {
                    visit_item(name, None);
                }
            }
        } else {
            for (k, item) in table {
                visit_item(k, Some(item));
            }
        }
        let non_fn_digest =
            hash_non_fn_entries_parallel(&non_fn_entries, &prehashed_map, None, false);
        let mut non_fn_state = NonFnUniverseState {
            non_fn_digest,
            universes: non_fn_universes,
            universe_by_item: non_fn_universe_by_item,
            used_u_idxs: Vec::new(),
            no_interns_items: non_fn_no_interns,
        };
        non_fn_state.rebuild_used_u_idxs();

        let run_chunk = |chunk: &[StageFnWorkItem<'_>]| -> Vec<(JsName, ComputedFnDigests)> {
            let mut scratch = TypeWalkScratch::new();
            let mut out = Vec::with_capacity(chunk.len());
            for &(name, item, func, interns, pre) in chunk {
                let d = compute_fn_exact_and_raw(
                    name,
                    item,
                    func,
                    interns,
                    pre,
                    need_raw,
                    &mut scratch,
                );
                out.push((name.clone(), d));
            }
            out
        };

        let computed: Vec<(JsName, ComputedFnDigests)> =
            if fn_work.len() > 16 && crate::par::num_threads() > 1 {
                let chunk_size = (fn_work.len() / (crate::par::num_threads() * 4)).clamp(16, 64);
                let chunks: Vec<&[StageFnWorkItem<'_>]> = fn_work.chunks(chunk_size).collect();
                crate::par::map(&chunks, |chunk| run_chunk(chunk))
                    .into_iter()
                    .flatten()
                    .collect()
            } else {
                run_chunk(&fn_work)
            };

        let mut exact = BTreeMap::new();
        let mut raw_id = BTreeMap::new();
        let mut local_raw_id = BTreeMap::new();
        let mut type_table_by_fn = BTreeMap::new();
        let mut erasable_non_react = BTreeSet::new();
        let mut erasable_react_str = BTreeSet::new();
        let mut react_memo_markers = BTreeSet::new();
        for (name, d) in computed {
            exact.insert(name.clone(), d.exact);
            if let Some(rw) = d.raw {
                raw_id.insert(name.clone(), rw);
            }
            if let Some(lrw) = d.local_raw {
                local_raw_id.insert(name.clone(), lrw);
            }
            if d.has_erasable_non_react {
                erasable_non_react.insert(name.clone());
            }
            if d.has_erasable_react_str {
                erasable_react_str.insert(name.clone());
            }
            if d.has_react_memo_marker {
                react_memo_markers.insert(name.clone());
            }
            type_table_by_fn.insert(name, d.fn_types);
        }
        Self {
            exact: Arc::new(exact),
            raw_id: Arc::new(raw_id),
            local_raw_id: Arc::new(local_raw_id),
            non_fn_digest,
            type_table_by_fn,
            universes,
            universe_by_item,
            non_fn_state: Arc::new(non_fn_state),
            declined_fns,
            known_interns_raw,
            erasable_non_react,
            erasable_react_str,
            react_memo_markers,
            has_raw_ids: need_raw,
            lazy_equiv: None,
            all_universes_cache: OnceLock::new(),
            live_universes_cache: OnceLock::new(),
        }
    }

    /// Consumes a Pre-O [`StageFnDigests`] and extracts a zero-copy [`PreONonFnHandoff`] for
    /// [`StageFnDigests::compute_post_o_cached`].
    pub(crate) fn into_pre_o_non_fn_handoff(self, table_len: usize) -> PreONonFnHandoff {
        PreONonFnHandoff {
            table_len,
            exact_ok_fns: self.exact,
            declined_fns: self.declined_fns,
            non_fn_state: self.non_fn_state,
            mutated_non_fn: false,
        }
    }

    /// Returns `true` if `name` was a declined function (`Err` or missing `Interns`) in `funcs`
    /// when this stage digest snapshot was computed.
    pub(crate) fn is_declined(&self, name: &JsName) -> bool {
        self.declined_fns.contains(name)
    }

    /// Daemon-cached Pre-O digest builder (`need_raw = false`) producing output bit-identical to
    /// [`StageFnDigests::compute_without_raw`].
    ///
    /// Reuses per-function `pre_o_fn_digests` for non-mutated functions, reuses `universe_by_arc`
    /// (`Arc::ptr_eq`) and `universe_by_obj` for unchanged `Interns`, caches non-Fn type closures,
    /// and avoids building `PrehashedInterns` for any `Interns` with fewer than 8 cache-missing
    /// functions.
    #[expect(
        clippy::too_many_lines,
        reason = "batched Pre-O digest cache probe, Arc/obj universe lookup, non-Fn hashing, and parallel miss compute"
    )]
    pub(crate) fn compute_pre_o_cached<F: Borrow<Func> + Sync>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        cache: &PostOB1MemCache,
        pre_o_fn_keys: &[(&JsName, Hash128)],
        mut trusted_obj_universe_key: impl FnMut(&JsName, &LinkItem) -> Option<Hash128>,
    ) -> Self {
        crate::profile::time("thin_lto.stage_fn_digests.pre_o", || {
            let mut exact = BTreeMap::new();
            let mut type_table_by_fn = BTreeMap::new();
            let mut erasable_non_react = BTreeSet::new();
            let mut erasable_react_str = BTreeSet::new();
            let mut react_memo_markers = BTreeSet::new();

            // 1. Batch-probe `pre_o_fn_digests` for every eligible Fn item without constructing
            //    redundant `hit_set` or full `key_by_name` maps.
            let mut probe_names: Vec<&JsName> = Vec::with_capacity(pre_o_fn_keys.len());
            let mut probe_keys: Vec<Hash128> = Vec::with_capacity(pre_o_fn_keys.len());
            for &(name, key) in pre_o_fn_keys {
                if funcs.get(name).is_some_and(Result::is_ok)
                    && table.get(name).is_some_and(|it| it.jir.interns().is_some())
                {
                    probe_names.push(name);
                    probe_keys.push(key);
                }
            }
            let hits = if probe_keys.is_empty() {
                Vec::new()
            } else {
                cache.get_pre_o_fn_digests_batch(&probe_keys)
            };
            let mut miss_key_by_name: BTreeMap<&JsName, Hash128> = BTreeMap::new();
            for ((name, key), hit_opt) in probe_names.into_iter().zip(probe_keys).zip(hits) {
                if let Some(d) = hit_opt {
                    exact.insert(name.clone(), d.exact);
                    type_table_by_fn.insert(name.clone(), d.fn_types);
                    if d.has_erasable_non_react {
                        erasable_non_react.insert(name.clone());
                    }
                    if d.has_erasable_react_str {
                        erasable_react_str.insert(name.clone());
                    }
                    if d.has_react_memo_marker {
                        react_memo_markers.insert(name.clone());
                    }
                } else {
                    miss_key_by_name.insert(name, key);
                }
            }

            // 2. Gather unique `Interns`, sample `(name, item)` for lazy trusted-obj fallback,
            //    retained `Arc<Interns>` handle, and per-Interns miss counts.
            struct PreOInternsEntry<'a> {
                interns: &'a Interns,
                arc: Option<Arc<Interns>>,
                sample_items: Vec<(&'a JsName, &'a LinkItem)>,
                miss_count: usize,
            }
            let mut unique_interns: BTreeMap<InternsKey<'_>, PreOInternsEntry<'_>> =
                BTreeMap::new();
            let mut miss_fns: Vec<(&JsName, &LinkItem, &Func, &Interns, Option<Hash128>)> =
                Vec::new();
            for (name, item) in table {
                let Some(interns) = item.jir.interns() else {
                    continue;
                };
                let ik = InternsKey::of(interns);
                let entry = unique_interns
                    .entry(ik)
                    .or_insert_with(|| PreOInternsEntry {
                        interns,
                        arc: extract_linked_interns_arc(item),
                        sample_items: Vec::new(),
                        miss_count: 0,
                    });
                if entry.arc.is_none() {
                    entry.arc = extract_linked_interns_arc(item);
                }
                if entry.sample_items.is_empty()
                    || (entry.sample_items.len() < 4
                        && !matches!(item.jir, LinkJir::EvictedFn { .. }))
                {
                    entry.sample_items.push((name, item));
                }
                if let Some(Ok(f)) = funcs.get(name) {
                    if !exact.contains_key(name) {
                        entry.miss_count += 1;
                        miss_fns.push((
                            name,
                            item,
                            f.borrow(),
                            interns,
                            miss_key_by_name.get(name).copied(),
                        ));
                    }
                }
            }

            // 3. Resolve `UniverseTypeTable` (and `PrehashedInterns` ONLY for `Interns` with >= 8
            //    cache-missing functions), probing `universe_by_arc` (`Arc::ptr_eq`) first and
            //    `universe_by_obj` second.
            let (prehashed_map, universe_by_ik, arc_by_ik) =
                crate::profile::time("thin_lto.stage_fn_digests.universes", || {
                    enum UniverseWork<'a> {
                        FullPrehash(
                            InternsKey<'a>,
                            &'a Interns,
                            Option<Arc<Interns>>,
                            Option<Hash128>,
                        ),
                        UniverseOnly(
                            InternsKey<'a>,
                            &'a Interns,
                            Option<Arc<Interns>>,
                            Option<Hash128>,
                        ),
                    }
                    let mut prehashed_map: BTreeMap<InternsKey<'_>, PrehashedInterns> =
                        BTreeMap::new();
                    let mut universe_by_ik: BTreeMap<InternsKey<'_>, UniverseTypeTable> =
                        BTreeMap::new();
                    let mut arc_by_ik: BTreeMap<InternsKey<'_>, Arc<Interns>> = BTreeMap::new();
                    let mut build_work: Vec<UniverseWork<'_>> = Vec::new();

                    for (ik, entry) in unique_interns {
                        if let Some(ref arc) = entry.arc {
                            arc_by_ik.insert(ik, Arc::clone(arc));
                        }
                        if entry.miss_count >= 8 {
                            let uk = entry
                                .sample_items
                                .iter()
                                .find_map(|&(n, it)| trusted_obj_universe_key(n, it));
                            build_work.push(UniverseWork::FullPrehash(
                                ik,
                                entry.interns,
                                entry.arc,
                                uk,
                            ));
                            continue;
                        }
                        if let Some(ref arc) = entry.arc {
                            if let Some((u, _)) = cache.get_universe_by_arc(arc) {
                                universe_by_ik.insert(ik, u);
                                continue;
                            }
                        }
                        let uk = entry
                            .sample_items
                            .iter()
                            .find_map(|&(n, it)| trusted_obj_universe_key(n, it));
                        if let Some(uk) = uk {
                            if let Some(u) = cache.get_universe_by_obj(uk) {
                                if let Some(arc) = entry.arc {
                                    cache.insert_universe_by_arc(arc, u.clone(), None);
                                }
                                universe_by_ik.insert(ik, u);
                                continue;
                            }
                        }
                        build_work.push(UniverseWork::UniverseOnly(
                            ik,
                            entry.interns,
                            entry.arc,
                            uk,
                        ));
                    }

                    type PreOUniverseBuilt<'b> = (
                        InternsKey<'b>,
                        UniverseTypeTable,
                        Option<PrehashedInterns>,
                        Option<Arc<Interns>>,
                        Option<Hash128>,
                    );
                    let allow_inner_par = build_work.len() <= 1;
                    let built_results: Vec<PreOUniverseBuilt<'_>> = if build_work.len() > 1
                        && crate::par::num_threads() > 1
                    {
                        crate::par::map_owned(build_work, |w| match w {
                            UniverseWork::FullPrehash(ik, ins, arc, uk) => {
                                let pre = PrehashedInterns::build(ins, false, false);
                                let u = pre.universe.clone();
                                (ik, u, Some(pre), arc, uk)
                            }
                            UniverseWork::UniverseOnly(ik, ins, arc, uk) => {
                                let u = build_universe_only(ins, false);
                                (ik, u, None, arc, uk)
                            }
                        })
                    } else {
                        build_work
                            .into_iter()
                            .map(|w| match w {
                                UniverseWork::FullPrehash(ik, ins, arc, uk) => {
                                    let pre = PrehashedInterns::build(ins, false, allow_inner_par);
                                    let u = pre.universe.clone();
                                    (ik, u, Some(pre), arc, uk)
                                }
                                UniverseWork::UniverseOnly(ik, ins, arc, uk) => {
                                    let u = build_universe_only(ins, allow_inner_par);
                                    (ik, u, None, arc, uk)
                                }
                            })
                            .collect()
                    };
                    for (ik, u, pre_opt, arc_opt, uk_opt) in built_results {
                        if let Some(arc) = arc_opt {
                            cache.insert_universe_by_arc(arc, u.clone(), None);
                        }
                        if let Some(uk) = uk_opt {
                            cache.insert_universe_by_obj(uk, u.clone());
                        }
                        universe_by_ik.insert(ik, u);
                        if let Some(pre) = pre_opt {
                            prehashed_map.insert(ik, pre);
                        }
                    }
                    (prehashed_map, universe_by_ik, arc_by_ik)
                });

            // 4. Deduplicate `UniverseTypeTable` slots and hash non-Fn items into `non_fn_digest`.
            let mut universes: Vec<UniverseTypeTable> = Vec::with_capacity(universe_by_ik.len());
            let mut universe_slot_by_canon: BTreeMap<(Hash128, Hash128), u32> = BTreeMap::new();
            let mut universe_slot_by_key: BTreeMap<InternsKey<'_>, u32> = BTreeMap::new();
            let mut known_interns_raw: Vec<(Arc<Interns>, u32, Option<Hash128>)> = Vec::new();
            for (&ik, u) in &universe_by_ik {
                let dedup_key = (u.header_hash, u.full_canon);
                let slot = *universe_slot_by_canon.entry(dedup_key).or_insert_with(|| {
                    let idx = universes.len() as u32;
                    universes.push(u.clone());
                    idx
                });
                universe_slot_by_key.insert(ik, slot);
                if let Some(arc) = arc_by_ik.get(&ik) {
                    register_known_interns(&mut known_interns_raw, Arc::clone(arc), slot, None);
                }
            }

            let mut universe_by_item: BTreeMap<JsName, u32> = BTreeMap::new();
            let mut non_fn_universes: Vec<UniverseTypeTable> = Vec::new();
            let mut non_fn_universe_slot_by_canon: BTreeMap<(Hash128, Hash128), u32> =
                BTreeMap::new();
            let mut non_fn_universe_by_item: BTreeMap<JsName, u32> = BTreeMap::new();
            let mut non_fn_no_interns: BTreeSet<JsName> = BTreeSet::new();
            let mut declined_fns: BTreeSet<JsName> = BTreeSet::new();
            let non_fn_digest = crate::profile::time("thin_lto.stage_fn_digests.non_fn", || {
                let mut non_fn_entries: Vec<NonFnWorkEntry<'_>> = Vec::new();
                for (k, item) in table {
                    let fn_entry = funcs.get(k);
                    if let Some(interns) = item.jir.interns() {
                        let ik = InternsKey::of(interns);
                        if let Some(&u_idx) = universe_slot_by_key.get(&ik) {
                            if fn_entry.is_some_and(Result::is_ok) {
                                universe_by_item.insert(k.clone(), u_idx);
                                continue;
                            }
                            let u = &universes[u_idx as usize];
                            let nf_slot = *non_fn_universe_slot_by_canon
                                .entry((u.header_hash, u.full_canon))
                                .or_insert_with(|| {
                                    let idx = non_fn_universes.len() as u32;
                                    non_fn_universes.push(u.clone());
                                    idx
                                });
                            non_fn_universe_by_item.insert(k.clone(), nf_slot);
                            if fn_entry.is_some() {
                                declined_fns.insert(k.clone());
                            }
                            non_fn_entries.push(NonFnWorkEntry {
                                name: k,
                                item: Some(item),
                                had_declined_func: fn_entry.is_some(),
                                u_full_canon: Some(u.full_canon),
                            });
                            continue;
                        }
                    }
                    non_fn_no_interns.insert(k.clone());
                    if fn_entry.is_some() {
                        declined_fns.insert(k.clone());
                    }
                    non_fn_entries.push(NonFnWorkEntry {
                        name: k,
                        item: Some(item),
                        had_declined_func: fn_entry.is_some(),
                        u_full_canon: None,
                    });
                }
                hash_non_fn_entries_parallel(&non_fn_entries, &prehashed_map, Some(cache), true)
            });
            let mut non_fn_state = NonFnUniverseState {
                non_fn_digest,
                universes: non_fn_universes,
                universe_by_item: non_fn_universe_by_item,
                used_u_idxs: Vec::new(),
                no_interns_items: non_fn_no_interns,
            };
            non_fn_state.rebuild_used_u_idxs();

            // 5. Compute ONLY cache-missing functions (using `PrehashedInterns` when built, otherwise
            //    `compute_fn_exact_and_raw_single`) and populate `pre_o_fn_digests`.
            if !miss_fns.is_empty() {
                let run_chunk =
                    |chunk: &[(&JsName, &LinkItem, &Func, &Interns, Option<Hash128>)]| {
                        let mut scratch = TypeWalkScratch::new();
                        let mut out = Vec::with_capacity(chunk.len());
                        for &(name, item, func, interns, key_opt) in chunk {
                            let d = if let Some(pre) = prehashed_map.get(&InternsKey::of(interns)) {
                                compute_fn_exact_and_raw(
                                    name,
                                    item,
                                    func,
                                    interns,
                                    pre,
                                    false,
                                    &mut scratch,
                                )
                            } else {
                                compute_fn_exact_and_raw_single(name, item, func, interns, false)
                            };
                            out.push((name.clone(), d, key_opt));
                        }
                        out
                    };
                type PreOFnMiss<'a> = (
                    &'a JsName,
                    &'a LinkItem,
                    &'a Func,
                    &'a Interns,
                    Option<Hash128>,
                );
                let computed = if miss_fns.len() > 16 && crate::par::num_threads() > 1 {
                    let chunk_size =
                        (miss_fns.len() / (crate::par::num_threads() * 4)).clamp(16, 64);
                    let chunks: Vec<&[PreOFnMiss<'_>]> = miss_fns.chunks(chunk_size).collect();
                    crate::par::map(&chunks, |c| run_chunk(c))
                        .into_iter()
                        .flatten()
                        .collect()
                } else {
                    run_chunk(&miss_fns)
                };
                let mut to_cache: Vec<(Hash128, CachedPreOFnDigest)> = Vec::new();
                for (name, d, key_opt) in computed {
                    exact.insert(name.clone(), d.exact);
                    if d.has_erasable_non_react {
                        erasable_non_react.insert(name.clone());
                    }
                    if d.has_erasable_react_str {
                        erasable_react_str.insert(name.clone());
                    }
                    if d.has_react_memo_marker {
                        react_memo_markers.insert(name.clone());
                    }
                    type_table_by_fn.insert(name, d.fn_types);
                    if let Some(k) = key_opt {
                        to_cache.push((
                            k,
                            CachedPreOFnDigest {
                                exact: d.exact,
                                fn_types: d.fn_types,
                                has_erasable_non_react: d.has_erasable_non_react,
                                has_erasable_react_str: d.has_erasable_react_str,
                                has_react_memo_marker: d.has_react_memo_marker,
                            },
                        ));
                    }
                }
                if !to_cache.is_empty() {
                    cache.insert_pre_o_fn_digests_batch(to_cache);
                }
            }

            Self {
                exact: Arc::new(exact),
                raw_id: Arc::new(BTreeMap::new()),
                local_raw_id: Arc::new(BTreeMap::new()),
                non_fn_digest,
                type_table_by_fn,
                universes,
                universe_by_item,
                non_fn_state: Arc::new(non_fn_state),
                declined_fns,
                known_interns_raw,
                erasable_non_react,
                erasable_react_str,
                react_memo_markers,
                has_raw_ids: false,
                lazy_equiv: None,
                all_universes_cache: OnceLock::new(),
                live_universes_cache: OnceLock::new(),
            }
        })
    }

    /// Daemon-cached Post-O digest builder (`need_raw = true`) producing output bit-identical to
    /// [`StageFnDigests::compute`].
    ///
    /// Probes `part_post_o_digests` per partition (validating retained `Arc<Interns>` handles via
    /// [`Arc::ptr_eq`] and raw backing-object `Interns` via `SectionId::Interns` checksum),
    /// adopts [`PreONonFnHandoff`] in O(1) when Phase O did not mutate any non-Fn item, and avoids
    /// building `PrehashedInterns` for `Interns` with fewer than 8 cache-missing functions.
    #[expect(
        clippy::too_many_lines,
        reason = "per-partition Post-O digest cache assembly, O(1) PreONonFnHandoff adoption, and selective PrehashedInterns building"
    )]
    pub(crate) fn compute_post_o_cached<F: Borrow<Func> + Sync>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        cache: &PostOB1MemCache,
        part_groups: &[(Option<Hash128>, Vec<JsName>)],
        pre_o_non_fn: Option<&PreONonFnHandoff>,
        mut trusted_non_fn_universe_key: impl FnMut(&JsName, &LinkItem) -> Option<Hash128>,
    ) -> Self {
        crate::profile::time("thin_lto.stage_fn_digests.post_o", || {
            let mut exact = BTreeMap::new();
            let mut raw_id = BTreeMap::new();
            let mut local_raw_id = BTreeMap::new();
            let mut type_table_by_fn = BTreeMap::new();
            let mut erasable_non_react = BTreeSet::new();
            let mut erasable_react_str = BTreeSet::new();
            let mut react_memo_markers = BTreeSet::new();
            let mut universes: Vec<UniverseTypeTable> = Vec::new();
            let mut universe_slot_by_canon: BTreeMap<(Hash128, Hash128), u32> = BTreeMap::new();
            let mut universe_by_item: BTreeMap<JsName, u32> = BTreeMap::new();
            let mut known_interns_raw: Vec<(Arc<Interns>, u32, Option<Hash128>)> = Vec::new();

            let mut miss_parts_to_cache: Vec<(Hash128, Vec<JsName>)> = Vec::new();

            // 1. Batch-probe `part_post_o_digests` for every partition with a valid cache key
            //    (single lock acquisition, zero `JsName` cloning on hit).
            let mut probe_keys: Vec<Hash128> = Vec::with_capacity(part_groups.len());
            let mut probe_groups: Vec<(Hash128, Vec<&JsName>)> =
                Vec::with_capacity(part_groups.len());
            for (key_opt, names) in part_groups {
                let Some(key) = *key_opt else {
                    continue;
                };
                let mut eligible_names: Vec<&JsName> = names
                    .iter()
                    .filter(|n| {
                        funcs.get(*n).is_some_and(Result::is_ok)
                            && table.get(*n).is_some_and(|it| it.jir.interns().is_some())
                    })
                    .collect();
                eligible_names.sort_unstable();
                probe_keys.push(key);
                probe_groups.push((key, eligible_names));
            }
            let part_hits = if probe_keys.is_empty() {
                Vec::new()
            } else {
                cache.get_part_post_o_digests_batch(&probe_keys)
            };
            for ((key, eligible_names), cached_opt) in probe_groups.into_iter().zip(part_hits) {
                let hit = cached_opt.filter(|entry| {
                    entry.fns.len() == eligible_names.len()
                        && entry.fn_interns_idx.len() == eligible_names.len()
                        && entry.fn_interns_idx.iter().zip(eligible_names.iter()).all(
                            |((n, pool_idx), &expected_n)| {
                                if n != expected_n {
                                    return false;
                                }
                                let Some((cached_ref, _, _)) =
                                    entry.interns_pool.get(*pool_idx as usize)
                                else {
                                    return false;
                                };
                                let Some(item) = table.get(n) else {
                                    return false;
                                };
                                match cached_ref {
                                    PartitionInternsRef::SharedArc(cached_arc) => {
                                        extract_linked_interns_arc(item).is_some_and(|live_arc| {
                                            Arc::ptr_eq(&live_arc, cached_arc)
                                        })
                                    }
                                    PartitionInternsRef::RawObject(cached_ck) => {
                                        extract_linked_interns_arc(item).is_none()
                                            && backing_object_interns_checksum(item)
                                                == Some(*cached_ck)
                                    }
                                }
                            },
                        )
                });
                if let Some(entry) = hit {
                    let mut u_remap: Vec<u32> = Vec::with_capacity(entry.universes.len());
                    for u in &entry.universes {
                        let slot = *universe_slot_by_canon
                            .entry((u.header_hash, u.full_canon))
                            .or_insert_with(|| {
                                let idx = universes.len() as u32;
                                universes.push(u.clone());
                                idx
                            });
                        u_remap.push(slot);
                    }
                    for (interns_ref, orig_u, raw_ins) in &entry.interns_pool {
                        if let PartitionInternsRef::SharedArc(arc) = interns_ref {
                            let mapped_u = u_remap[*orig_u as usize];
                            register_known_interns(
                                &mut known_interns_raw,
                                Arc::clone(arc),
                                mapped_u,
                                Some(*raw_ins),
                            );
                        }
                    }
                    for (name, &d) in &entry.fns {
                        exact.insert(name.clone(), d.exact);
                        raw_id.insert(name.clone(), d.raw);
                        local_raw_id.insert(name.clone(), d.local_raw);
                        type_table_by_fn.insert(name.clone(), d.fn_types);
                        if d.has_erasable_non_react {
                            erasable_non_react.insert(name.clone());
                        }
                        if d.has_erasable_react_str {
                            erasable_react_str.insert(name.clone());
                        }
                        if d.has_react_memo_marker {
                            react_memo_markers.insert(name.clone());
                        }
                        if let Some(&orig_u) = entry.universe_by_fn.get(name) {
                            universe_by_item.insert(name.clone(), u_remap[orig_u as usize]);
                        }
                    }
                } else if !eligible_names.is_empty() {
                    miss_parts_to_cache.push((key, eligible_names.into_iter().cloned().collect()));
                }
            }

            // 2. Scan `funcs` once to collect missing Fn work, `declined_fns`, and verify whether
            //    `PreONonFnHandoff` can be adopted in O(1) without touching `table`'s non-Fn items.
            struct FnMissInternsEntry<'a> {
                interns: &'a Interns,
                arc: Option<Arc<Interns>>,
                fn_count: usize,
            }
            let mut fn_miss_interns: BTreeMap<InternsKey<'_>, FnMissInternsEntry<'_>> =
                BTreeMap::new();
            let mut miss_fn_work: Vec<(&JsName, &LinkItem, &Func, &Interns)> = Vec::new();
            let mut declined_fns: BTreeSet<JsName> = BTreeSet::new();
            let mut ok_fn_count = 0usize;
            let mut handoff_valid =
                pre_o_non_fn.is_some_and(|h| !h.mutated_non_fn && h.table_len == table.len());

            for (name, res) in funcs {
                let item_opt = table.get(name);
                let interns_opt = item_opt.and_then(|it| it.jir.interns());
                if let (Ok(f), Some(item), Some(interns)) = (res, item_opt, interns_opt) {
                    ok_fn_count += 1;
                    if handoff_valid {
                        if let Some(h) = pre_o_non_fn {
                            if !h.exact_ok_fns.contains_key(name) {
                                handoff_valid = false;
                            }
                        }
                    }
                    if !exact.contains_key(name) {
                        let ik = InternsKey::of(interns);
                        let slot =
                            fn_miss_interns
                                .entry(ik)
                                .or_insert_with(|| FnMissInternsEntry {
                                    interns,
                                    arc: extract_linked_interns_arc(item),
                                    fn_count: 0,
                                });
                        if slot.arc.is_none() {
                            slot.arc = extract_linked_interns_arc(item);
                        }
                        slot.fn_count += 1;
                        miss_fn_work.push((name, item, f.borrow(), interns));
                    }
                } else if item_opt.is_some() {
                    declined_fns.insert(name.clone());
                    if handoff_valid {
                        if let Some(h) = pre_o_non_fn {
                            if !h.declined_fns.contains(name) {
                                handoff_valid = false;
                            }
                        }
                    }
                }
            }
            if let Some(h) = pre_o_non_fn {
                if ok_fn_count != h.exact_ok_fns.len() || declined_fns.len() != h.declined_fns.len()
                {
                    handoff_valid = false;
                }
            }

            let mut known_by_ik: BTreeMap<InternsKey<'_>, (u32, Option<Hash128>)> = BTreeMap::new();
            let mut known_arc_set: BTreeSet<InternsKey<'_>> = BTreeSet::new();
            let mut pending_known_registers: Vec<(Arc<Interns>, u32, Option<Hash128>)> = Vec::new();
            for (arc, u_idx, raw_opt) in &known_interns_raw {
                let ik = InternsKey::of(arc.as_ref());
                known_by_ik.insert(ik, (*u_idx, *raw_opt));
                known_arc_set.insert(ik);
            }

            // 3. Resolve `fn_miss_interns`: build `PrehashedInterns` ONLY for `Interns` with >= 8
            //    cache-missing functions; for smaller batches reuse `known_by_ik` /
            //    `universe_by_arc` or compute `build_universe_and_raw_only`.
            let prehashed_map: BTreeMap<InternsKey<'_>, PrehashedInterns> =
                crate::profile::time("thin_lto.stage_fn_digests.universes", || {
                    enum FnMissBuildTask<'a> {
                        Prehash {
                            ik: InternsKey<'a>,
                            ins: &'a Interns,
                            arc: Option<Arc<Interns>>,
                            existing_raw: Option<Hash128>,
                        },
                        Light {
                            ik: InternsKey<'a>,
                            ins: &'a Interns,
                            arc: Option<Arc<Interns>>,
                        },
                    }
                    enum FnMissBuilt<'a> {
                        Prehash(InternsKey<'a>, PrehashedInterns, Option<Arc<Interns>>),
                        Light(
                            InternsKey<'a>,
                            UniverseTypeTable,
                            Hash128,
                            Option<Arc<Interns>>,
                        ),
                    }
                    let mut tasks: Vec<FnMissBuildTask<'_>> = Vec::new();
                    for (ik, entry) in fn_miss_interns {
                        if entry.fn_count >= 8 {
                            let existing_raw =
                                known_by_ik.get(&ik).and_then(|&(_, r)| r).or_else(|| {
                                    entry
                                        .arc
                                        .as_ref()
                                        .and_then(|arc| cache.get_universe_by_arc(arc))
                                        .and_then(|(_, r)| r)
                                });
                            tasks.push(FnMissBuildTask::Prehash {
                                ik,
                                ins: entry.interns,
                                arc: entry.arc,
                                existing_raw,
                            });
                        } else {
                            if let Some(&(_, Some(_))) = known_by_ik.get(&ik) {
                                continue;
                            }
                            if let Some(ref arc) = entry.arc {
                                if let Some((u, Some(raw_ins))) = cache.get_universe_by_arc(arc) {
                                    let u_idx = Self::intern_universe_in(&mut universes, &u);
                                    known_by_ik.insert(ik, (u_idx, Some(raw_ins)));
                                    if known_arc_set.insert(ik) {
                                        pending_known_registers.push((
                                            Arc::clone(arc),
                                            u_idx,
                                            Some(raw_ins),
                                        ));
                                    }
                                    continue;
                                }
                            }
                            tasks.push(FnMissBuildTask::Light {
                                ik,
                                ins: entry.interns,
                                arc: entry.arc,
                            });
                        }
                    }

                    let allow_inner = tasks.len() <= 1;
                    let built: Vec<FnMissBuilt<'_>> =
                        if tasks.len() > 1 && crate::par::num_threads() > 1 {
                            crate::par::map_owned(tasks, |task| match task {
                                FnMissBuildTask::Prehash {
                                    ik,
                                    ins,
                                    arc,
                                    existing_raw,
                                } => {
                                    let mut pre =
                                        PrehashedInterns::build(ins, existing_raw.is_none(), false);
                                    if let Some(r) = existing_raw {
                                        pre.raw_ins = r;
                                    }
                                    FnMissBuilt::Prehash(ik, pre, arc)
                                }
                                FnMissBuildTask::Light { ik, ins, arc } => {
                                    let (u, raw_ins) = build_universe_and_raw_only(ins);
                                    FnMissBuilt::Light(ik, u, raw_ins, arc)
                                }
                            })
                        } else {
                            tasks
                                .into_iter()
                                .map(|task| match task {
                                    FnMissBuildTask::Prehash {
                                        ik,
                                        ins,
                                        arc,
                                        existing_raw,
                                    } => {
                                        let mut pre = PrehashedInterns::build(
                                            ins,
                                            existing_raw.is_none(),
                                            allow_inner,
                                        );
                                        if let Some(r) = existing_raw {
                                            pre.raw_ins = r;
                                        }
                                        FnMissBuilt::Prehash(ik, pre, arc)
                                    }
                                    FnMissBuildTask::Light { ik, ins, arc } => {
                                        let (u, raw_ins) = build_universe_and_raw_only(ins);
                                        FnMissBuilt::Light(ik, u, raw_ins, arc)
                                    }
                                })
                                .collect()
                        };

                    let mut prehashed_map: BTreeMap<InternsKey<'_>, PrehashedInterns> =
                        BTreeMap::new();
                    for item in built {
                        match item {
                            FnMissBuilt::Prehash(ik, pre, arc_opt) => {
                                let u_idx = Self::intern_universe_in(&mut universes, &pre.universe);
                                known_by_ik.insert(ik, (u_idx, Some(pre.raw_ins)));
                                if let Some(arc) = arc_opt {
                                    cache.insert_universe_by_arc(
                                        Arc::clone(&arc),
                                        pre.universe.clone(),
                                        Some(pre.raw_ins),
                                    );
                                    if known_arc_set.insert(ik) {
                                        pending_known_registers.push((
                                            arc,
                                            u_idx,
                                            Some(pre.raw_ins),
                                        ));
                                    }
                                }
                                prehashed_map.insert(ik, pre);
                            }
                            FnMissBuilt::Light(ik, u, raw_ins, arc_opt) => {
                                let u_idx = Self::intern_universe_in(&mut universes, &u);
                                known_by_ik.insert(ik, (u_idx, Some(raw_ins)));
                                if let Some(arc) = arc_opt {
                                    cache.insert_universe_by_arc(
                                        Arc::clone(&arc),
                                        u,
                                        Some(raw_ins),
                                    );
                                    if known_arc_set.insert(ik) {
                                        pending_known_registers.push((arc, u_idx, Some(raw_ins)));
                                    }
                                }
                            }
                        }
                    }
                    prehashed_map
                });

            // Register `universe_by_item` for every missed Fn item.
            for &(name, _, _, interns) in &miss_fn_work {
                if let Some(&(u_idx, _)) = known_by_ik.get(&InternsKey::of(interns)) {
                    universe_by_item.insert(name.clone(), u_idx);
                }
            }

            // 4. Adopt Pre-O non-Fn state in O(1) when valid, or fall back to parallel batched
            //    non-Fn hashing (scanning only non-Fn items not already covered by `known_by_ik`).
            let non_fn_state: Arc<NonFnUniverseState> = if let (true, Some(h)) =
                (handoff_valid, pre_o_non_fn)
            {
                record_daemon_profile_hit("daemon.post_o_non_fn_handoff_hit");
                Arc::clone(&h.non_fn_state)
            } else {
                struct NonFnExtraInterns<'a> {
                    interns: &'a Interns,
                    arc: Option<Arc<Interns>>,
                    samples: Vec<(&'a JsName, &'a LinkItem)>,
                }
                let mut non_fn_extra_interns: BTreeMap<InternsKey<'_>, NonFnExtraInterns<'_>> =
                    BTreeMap::new();
                for (name, item) in table {
                    if funcs.get(name).is_some_and(Result::is_ok) {
                        continue;
                    }
                    let Some(interns) = item.jir.interns() else {
                        continue;
                    };
                    let ik = InternsKey::of(interns);
                    if known_by_ik.contains_key(&ik) {
                        continue;
                    }
                    let entry =
                        non_fn_extra_interns
                            .entry(ik)
                            .or_insert_with(|| NonFnExtraInterns {
                                interns,
                                arc: extract_linked_interns_arc(item),
                                samples: Vec::new(),
                            });
                    if entry.arc.is_none() {
                        entry.arc = extract_linked_interns_arc(item);
                    }
                    entry.samples.push((name, item));
                }

                let mut non_fn_universes: Vec<UniverseTypeTable> = Vec::new();
                let mut nf_slot_by_canon: BTreeMap<(Hash128, Hash128), u32> = BTreeMap::new();
                let mut nf_slot_by_ik: BTreeMap<InternsKey<'_>, u32> = BTreeMap::new();
                for (&ik, &(u_idx, _)) in &known_by_ik {
                    let u = &universes[u_idx as usize];
                    let slot = *nf_slot_by_canon
                        .entry((u.header_hash, u.full_canon))
                        .or_insert_with(|| {
                            let idx = non_fn_universes.len() as u32;
                            non_fn_universes.push(u.clone());
                            idx
                        });
                    nf_slot_by_ik.insert(ik, slot);
                }

                if !non_fn_extra_interns.is_empty() {
                    crate::profile::time("thin_lto.stage_fn_digests.universes", || {
                        type NonFnUniverseBuild<'b> = (
                            InternsKey<'b>,
                            &'b Interns,
                            Option<Arc<Interns>>,
                            Option<Hash128>,
                        );
                        type NonFnUniverseBuilt<'b> = (
                            InternsKey<'b>,
                            UniverseTypeTable,
                            Option<Arc<Interns>>,
                            Option<Hash128>,
                        );
                        let mut non_fn_build: Vec<NonFnUniverseBuild<'_>> = Vec::new();
                        for (ik, entry) in non_fn_extra_interns {
                            if let Some(ref arc) = entry.arc {
                                if let Some((u, raw_opt)) = cache.get_universe_by_arc(arc) {
                                    let slot = *nf_slot_by_canon
                                        .entry((u.header_hash, u.full_canon))
                                        .or_insert_with(|| {
                                            let idx = non_fn_universes.len() as u32;
                                            non_fn_universes.push(u.clone());
                                            idx
                                        });
                                    nf_slot_by_ik.insert(ik, slot);
                                    if known_arc_set.insert(ik) {
                                        let fn_u = Self::intern_universe_in(&mut universes, &u);
                                        pending_known_registers.push((
                                            Arc::clone(arc),
                                            fn_u,
                                            raw_opt,
                                        ));
                                    }
                                    continue;
                                }
                            }
                            let uk_opt = entry
                                .samples
                                .iter()
                                .find_map(|&(n, it)| trusted_non_fn_universe_key(n, it));
                            if let Some(uk) = uk_opt {
                                if let Some(u) = cache.get_universe_by_obj(uk) {
                                    let slot = *nf_slot_by_canon
                                        .entry((u.header_hash, u.full_canon))
                                        .or_insert_with(|| {
                                            let idx = non_fn_universes.len() as u32;
                                            non_fn_universes.push(u.clone());
                                            idx
                                        });
                                    nf_slot_by_ik.insert(ik, slot);
                                    if let Some(arc) = entry.arc {
                                        cache.insert_universe_by_arc(
                                            Arc::clone(&arc),
                                            u.clone(),
                                            None,
                                        );
                                        if known_arc_set.insert(ik) {
                                            let fn_u = Self::intern_universe_in(&mut universes, &u);
                                            pending_known_registers.push((arc, fn_u, None));
                                        }
                                    }
                                    continue;
                                }
                            }
                            non_fn_build.push((ik, entry.interns, entry.arc, uk_opt));
                        }
                        if !non_fn_build.is_empty() {
                            let allow_inner = non_fn_build.len() <= 1;
                            let built: Vec<NonFnUniverseBuilt<'_>> =
                                if non_fn_build.len() > 1 && crate::par::num_threads() > 1 {
                                    crate::par::map_owned(non_fn_build, |(ik, ins, arc, uk)| {
                                        (ik, build_universe_only(ins, false), arc, uk)
                                    })
                                } else {
                                    non_fn_build
                                        .into_iter()
                                        .map(|(ik, ins, arc, uk)| {
                                            (ik, build_universe_only(ins, allow_inner), arc, uk)
                                        })
                                        .collect()
                                };
                            for (ik, u, arc_opt, uk_opt) in built {
                                if let Some(uk) = uk_opt {
                                    cache.insert_universe_by_obj(uk, u.clone());
                                }
                                let slot = *nf_slot_by_canon
                                    .entry((u.header_hash, u.full_canon))
                                    .or_insert_with(|| {
                                        let idx = non_fn_universes.len() as u32;
                                        non_fn_universes.push(u.clone());
                                        idx
                                    });
                                nf_slot_by_ik.insert(ik, slot);
                                if let Some(arc) = arc_opt {
                                    cache.insert_universe_by_arc(Arc::clone(&arc), u.clone(), None);
                                    if known_arc_set.insert(ik) {
                                        let fn_u = Self::intern_universe_in(&mut universes, &u);
                                        pending_known_registers.push((arc, fn_u, None));
                                    }
                                }
                            }
                        }
                    });
                }

                let mut non_fn_universe_by_item: BTreeMap<JsName, u32> = BTreeMap::new();
                let mut non_fn_no_interns: BTreeSet<JsName> = BTreeSet::new();
                let non_fn_digest =
                    crate::profile::time("thin_lto.stage_fn_digests.non_fn", || {
                        let mut non_fn_entries: Vec<NonFnWorkEntry<'_>> = Vec::new();
                        for (k, item) in table {
                            let fn_entry = funcs.get(k);
                            if fn_entry.is_some_and(Result::is_ok) && item.jir.interns().is_some() {
                                continue;
                            }
                            let mut u_full_canon = None;
                            if let Some(interns) = item.jir.interns() {
                                if let Some(&nf_slot) = nf_slot_by_ik.get(&InternsKey::of(interns))
                                {
                                    non_fn_universe_by_item.insert(k.clone(), nf_slot);
                                    u_full_canon =
                                        Some(non_fn_universes[nf_slot as usize].full_canon);
                                }
                            } else {
                                non_fn_no_interns.insert(k.clone());
                            }
                            non_fn_entries.push(NonFnWorkEntry {
                                name: k,
                                item: Some(item),
                                had_declined_func: fn_entry.is_some(),
                                u_full_canon,
                            });
                        }
                        hash_non_fn_entries_parallel(
                            &non_fn_entries,
                            &prehashed_map,
                            Some(cache),
                            true,
                        )
                    });
                let mut state = NonFnUniverseState {
                    non_fn_digest,
                    universes: non_fn_universes,
                    universe_by_item: non_fn_universe_by_item,
                    used_u_idxs: Vec::new(),
                    no_interns_items: non_fn_no_interns,
                };
                state.rebuild_used_u_idxs();
                Arc::new(state)
            };
            let non_fn_digest = non_fn_state.non_fn_digest;

            // 5. Compute missing Fn items in parallel.
            if !miss_fn_work.is_empty() {
                let run_chunk = |chunk: &[(&JsName, &LinkItem, &Func, &Interns)]| {
                    let mut scratch = TypeWalkScratch::new();
                    let mut out = Vec::with_capacity(chunk.len());
                    for &(name, item, func, interns) in chunk {
                        let ik = InternsKey::of(interns);
                        let d = if let Some(pre) = prehashed_map.get(&ik) {
                            compute_fn_exact_and_raw(
                                name,
                                item,
                                func,
                                interns,
                                pre,
                                true,
                                &mut scratch,
                            )
                        } else {
                            let known_raw = known_by_ik.get(&ik).and_then(|&(_, r)| r);
                            compute_fn_exact_and_raw_single_with_raw_ins(
                                name, item, func, interns, true, known_raw,
                            )
                        };
                        out.push((name.clone(), d));
                    }
                    out
                };
                let computed: Vec<(JsName, ComputedFnDigests)> =
                    if miss_fn_work.len() > 16 && crate::par::num_threads() > 1 {
                        let chunk_size =
                            (miss_fn_work.len() / (crate::par::num_threads() * 4)).clamp(16, 64);
                        let chunks: Vec<&[(&JsName, &LinkItem, &Func, &Interns)]> =
                            miss_fn_work.chunks(chunk_size).collect();
                        crate::par::map(&chunks, |c| run_chunk(c))
                            .into_iter()
                            .flatten()
                            .collect()
                    } else {
                        run_chunk(&miss_fn_work)
                    };
                for (name, d) in computed {
                    exact.insert(name.clone(), d.exact);
                    if let Some(rw) = d.raw {
                        raw_id.insert(name.clone(), rw);
                    }
                    if let Some(lrw) = d.local_raw {
                        local_raw_id.insert(name.clone(), lrw);
                    }
                    if d.has_erasable_non_react {
                        erasable_non_react.insert(name.clone());
                    }
                    if d.has_erasable_react_str {
                        erasable_react_str.insert(name.clone());
                    }
                    if d.has_react_memo_marker {
                        react_memo_markers.insert(name.clone());
                    }
                    type_table_by_fn.insert(name, d.fn_types);
                }
            }

            // 6. Populate `part_post_o_digests` for each missed partition whose items carry either
            //    a shared `Arc<Interns>` or a raw backing-object `Interns` checksum.
            for (key, eligible_names) in miss_parts_to_cache {
                let mut part_fns = BTreeMap::new();
                let mut part_universes: Vec<UniverseTypeTable> = Vec::new();
                let mut part_universe_by_fn = BTreeMap::new();
                let mut interns_pool: Vec<(PartitionInternsRef, u32, Hash128)> = Vec::new();
                let mut fn_interns_idx: Vec<(JsName, u32)> =
                    Vec::with_capacity(eligible_names.len());
                let mut all_cacheable = true;

                for name in eligible_names {
                    let (Some(&ex), Some(&rw), Some(&lrw), Some(&tt), Some(item), Some(&u_idx)) = (
                        exact.get(&name),
                        raw_id.get(&name),
                        local_raw_id.get(&name),
                        type_table_by_fn.get(&name),
                        table.get(&name),
                        universe_by_item.get(&name),
                    ) else {
                        all_cacheable = false;
                        break;
                    };
                    let Some(interns) = item.jir.interns() else {
                        all_cacheable = false;
                        break;
                    };
                    let Some(raw_ins) = known_by_ik
                        .get(&InternsKey::of(interns))
                        .and_then(|&(_, r)| r)
                    else {
                        all_cacheable = false;
                        break;
                    };
                    let local_u =
                        Self::intern_universe_in(&mut part_universes, &universes[u_idx as usize]);
                    let pool_idx = if let Some(arc) = extract_linked_interns_arc(item) {
                        if let Some(pos) = interns_pool.iter().position(|(r, _, _)| {
                            matches!(r, PartitionInternsRef::SharedArc(a) if Arc::ptr_eq(a, &arc))
                        }) {
                            pos as u32
                        } else {
                            let pos = interns_pool.len() as u32;
                            interns_pool.push((
                                PartitionInternsRef::SharedArc(arc),
                                local_u,
                                raw_ins,
                            ));
                            pos
                        }
                    } else if let Some(ck) = backing_object_interns_checksum(item) {
                        if let Some(pos) = interns_pool.iter().position(|(r, _, _)| {
                            matches!(r, PartitionInternsRef::RawObject(prev_ck) if *prev_ck == ck)
                        }) {
                            pos as u32
                        } else {
                            let pos = interns_pool.len() as u32;
                            interns_pool.push((
                                PartitionInternsRef::RawObject(ck),
                                local_u,
                                raw_ins,
                            ));
                            pos
                        }
                    } else {
                        all_cacheable = false;
                        break;
                    };
                    part_universe_by_fn.insert(name.clone(), local_u);
                    fn_interns_idx.push((name.clone(), pool_idx));
                    part_fns.insert(
                        name.clone(),
                        CachedStageFnDigest {
                            exact: ex,
                            raw: rw,
                            local_raw: lrw,
                            fn_types: tt,
                            has_erasable_non_react: erasable_non_react.contains(&name),
                            has_erasable_react_str: erasable_react_str.contains(&name),
                            has_react_memo_marker: react_memo_markers.contains(&name),
                        },
                    );
                }
                if all_cacheable && !part_fns.is_empty() {
                    cache.insert_part_post_o_digests(
                        key,
                        Arc::new(CachedPartitionStageDigests {
                            fns: part_fns,
                            universes: part_universes,
                            universe_by_fn: part_universe_by_fn,
                            interns_pool,
                            fn_interns_idx,
                        }),
                    );
                }
            }

            drop(known_by_ik);
            drop(known_arc_set);
            for (arc, u_idx, raw_opt) in pending_known_registers {
                register_known_interns(&mut known_interns_raw, arc, u_idx, raw_opt);
            }

            Self {
                exact: Arc::new(exact),
                raw_id: Arc::new(raw_id),
                local_raw_id: Arc::new(local_raw_id),
                non_fn_digest,
                type_table_by_fn,
                universes,
                universe_by_item,
                non_fn_state,
                declined_fns,
                known_interns_raw,
                erasable_non_react,
                erasable_react_str,
                react_memo_markers,
                has_raw_ids: true,
                lazy_equiv: None,
                all_universes_cache: OnceLock::new(),
                live_universes_cache: OnceLock::new(),
            }
        })
    }

    /// Advances an existing Post-O [`StageFnDigests`] to Post-ABI in O(|abi_dirty|), keeping all
    /// `AbiPlan::noop_witness_for` functions untouched in O(1), probing `part_post_abi_digests`
    /// per ABI-active partition, and hashing only the remaining ABI-dirty functions.
    ///
    /// Produces output 100% bit-identical to [`StageFnDigests::compute`].
    #[expect(
        clippy::too_many_lines,
        reason = "per-group Post-ABI digest cache probing, hit application, incremental dirty updates, and cache population"
    )]
    pub(crate) fn advance_to_post_abi_cached<F: Borrow<Func> + Sync>(
        mut self,
        table: &BTreeMap<JsName, LinkItem>,
        rewritten_funcs: &BTreeMap<JsName, Result<F, Decline>>,
        cache: &PostOB1MemCache,
        abi_groups: &[PostAbiGroupDigestInput<'_>],
        untracked_dirty: &BTreeSet<JsName>,
    ) -> Self {
        type PendingAbiGroupInsert = (
            Hash128,
            Vec<JsName>,
            BTreeMap<ItemId, FlatSig>,
            Vec<(JsName, Option<FlatSig>)>,
        );
        debug_assert!(
            self.has_raw_ids,
            "invariant: advance_to_post_abi_cached requires Post-O digests with raw IDs"
        );
        crate::profile::time("thin_lto.stage_fn_digests.post_abi", || {
            self.lazy_equiv = None;
            self.all_universes_cache = OnceLock::new();
            self.live_universes_cache = OnceLock::new();

            let mut to_compute: BTreeSet<JsName> = untracked_dirty.clone();
            let mut cache_hits_to_apply: Vec<(JsName, CachedStageFnDigest, Option<JsName>)> =
                Vec::new();
            let mut pending_group_inserts: Vec<PendingAbiGroupInsert> = Vec::new();
            let dyn_witness = crate::opt::dynamic_witness::enabled();

            struct PreparedAbiGroup<'b> {
                plan: &'b AbiPlan,
                group_key: Hash128,
                cacheable_dirty: Vec<JsName>,
            }
            let mut prepared_groups: Vec<PreparedAbiGroup<'_>> =
                Vec::with_capacity(abi_groups.len());
            let mut group_probe_keys: Vec<Hash128> = Vec::with_capacity(abi_groups.len());

            for group in abi_groups {
                let plan = group.plan;
                let mut cacheable_dirty: Vec<JsName> = Vec::new();
                for name in &group.dirty_fns {
                    if group.site_retargeted.contains(name) {
                        to_compute.insert(name.clone());
                    } else {
                        cacheable_dirty.push(name.clone());
                    }
                }
                cacheable_dirty.sort();
                cacheable_dirty.dedup();
                if cacheable_dirty.is_empty() {
                    continue;
                }

                let mut kh = Hasher128::new();
                kh.write(b"mires.post_o_cache.part_post_abi_digests.v1\0");
                kh.write(&exe_fingerprint().to_bytes());
                kh.write(&[u8::from(dyn_witness)]);
                kh.write(&(plan.spill_names().len() as u64).to_le_bytes());
                for s in plan.spill_names() {
                    hash_str_lp(&mut kh, s.as_str());
                }
                match plan.sentinel_err_name() {
                    Some(se) => {
                        kh.write(&[1]);
                        hash_str_lp(&mut kh, se.as_str());
                    }
                    None => kh.write(&[0]),
                }
                kh.write(&(plan.clones().len() as u64).to_le_bytes());
                for (clone_n, src_n) in plan.clones() {
                    hash_str_lp(&mut kh, clone_n.as_str());
                    hash_str_lp(&mut kh, src_n.as_str());
                }
                kh.write(&(plan.synthetic_items.len() as u64).to_le_bytes());
                for (n, &id) in &plan.synthetic_items {
                    hash_str_lp(&mut kh, n.as_str());
                    hash_item_id(&mut kh, id);
                }
                hash_name_set(&mut kh, plan.touched_names());
                kh.write(&(plan.flat_map().len() as u64).to_le_bytes());
                for &id in plan.flat_map().keys() {
                    hash_item_id(&mut kh, id);
                }
                let mut retargeted: Vec<&JsName> = plan.retargeted_callers().collect();
                retargeted.sort();
                kh.write(&(retargeted.len() as u64).to_le_bytes());
                for caller in retargeted {
                    hash_str_lp(&mut kh, caller.as_str());
                    let map = plan.call_retargets(caller);
                    kh.write(&(map.len() as u64).to_le_bytes());
                    for (&id, target) in map {
                        hash_item_id(&mut kh, id);
                        hash_str_lp(&mut kh, target.as_str());
                    }
                }

                let mut key_valid = true;
                for name in &cacheable_dirty {
                    let Some(Ok(f)) = rewritten_funcs.get(name) else {
                        key_valid = false;
                        break;
                    };
                    let Some(item) = table.get(name) else {
                        key_valid = false;
                        break;
                    };
                    let src_name = plan.clones().get(name).unwrap_or(name);
                    let (Some(pre_raw), Some(pre_local_raw)) =
                        (self.raw_of(src_name), self.local_raw_of(src_name))
                    else {
                        key_valid = false;
                        break;
                    };
                    let func = f.borrow();
                    hash_item_metadata(&mut kh, name, item);
                    hash_item_id(&mut kh, func.item);
                    kh.write(&pre_raw.to_bytes());
                    kh.write(&pre_local_raw.to_bytes());
                }
                if !key_valid {
                    to_compute.extend(cacheable_dirty);
                    continue;
                }
                let group_key = kh.finish();
                group_probe_keys.push(group_key);
                prepared_groups.push(PreparedAbiGroup {
                    plan,
                    group_key,
                    cacheable_dirty,
                });
            }

            let group_hits = if group_probe_keys.is_empty() {
                Vec::new()
            } else {
                cache.get_part_post_abi_digests_batch(&group_probe_keys)
            };

            let known_by_ik: BTreeMap<InternsKey<'_>, (u32, Option<Hash128>)> = self
                .known_interns_raw
                .iter()
                .map(|(arc, u_idx, raw_opt)| (InternsKey::of(arc.as_ref()), (*u_idx, *raw_opt)))
                .collect();

            for (prep, cached_opt) in prepared_groups.into_iter().zip(group_hits) {
                let PreparedAbiGroup {
                    plan,
                    group_key,
                    cacheable_dirty,
                } = prep;
                let hit = cached_opt.filter(|entry| {
                    entry.fns.len() == cacheable_dirty.len()
                        && entry.fn_interns_idx.len() == cacheable_dirty.len()
                        && entry.expected_target_sigs.len() == cacheable_dirty.len()
                        && entry.expected_flat == *plan.flat_map()
                        && entry
                            .expected_target_sigs
                            .iter()
                            .zip(cacheable_dirty.iter())
                            .all(|((en, esig), dn)| {
                                en == dn
                                    && rewritten_funcs
                                        .get(dn)
                                        .and_then(|r| r.as_ref().ok())
                                        .is_some_and(|f| {
                                            plan.target_signature(dn, f.borrow().item)
                                                == esig.as_ref()
                                        })
                            })
                        && entry.fn_interns_idx.iter().all(|(n, pool_idx)| {
                            let Some((cached_arc, cached_raw_ins)) =
                                entry.interns_pool.get(*pool_idx as usize)
                            else {
                                return false;
                            };
                            table
                                .get(n)
                                .and_then(extract_linked_interns_arc)
                                .is_some_and(|live_arc| {
                                    Arc::ptr_eq(&live_arc, cached_arc)
                                        || cached_raw_ins.is_some_and(|cr| {
                                            known_by_ik
                                                .get(&InternsKey::of(live_arc.as_ref()))
                                                .and_then(|&(_, r)| r)
                                                == Some(cr)
                                        })
                                })
                        })
                });

                if let Some(entry) = hit {
                    for (name, &d) in &entry.fns {
                        let clone_src = plan.clones().get(name).cloned();
                        cache_hits_to_apply.push((name.clone(), d, clone_src));
                    }
                } else {
                    let cur_target_sigs: Vec<(JsName, Option<FlatSig>)> = cacheable_dirty
                        .iter()
                        .map(|name| {
                            let sig = rewritten_funcs
                                .get(name)
                                .and_then(|r| r.as_ref().ok())
                                .and_then(|f| {
                                    plan.target_signature(name, f.borrow().item).cloned()
                                });
                            (name.clone(), sig)
                        })
                        .collect();
                    to_compute.extend(cacheable_dirty.iter().cloned());
                    pending_group_inserts.push((
                        group_key,
                        cacheable_dirty,
                        plan.flat_map().clone(),
                        cur_target_sigs,
                    ));
                }
            }
            drop(known_by_ik);

            // Apply cached Post-ABI group hits directly.
            if !cache_hits_to_apply.is_empty() {
                let exact_map = Arc::make_mut(&mut self.exact);
                let raw_map = Arc::make_mut(&mut self.raw_id);
                let local_raw_map = Arc::make_mut(&mut self.local_raw_id);
                for (name, d, clone_src) in cache_hits_to_apply {
                    exact_map.insert(name.clone(), d.exact);
                    raw_map.insert(name.clone(), d.raw);
                    local_raw_map.insert(name.clone(), d.local_raw);
                    self.type_table_by_fn.insert(name.clone(), d.fn_types);
                    if d.has_erasable_non_react {
                        self.erasable_non_react.insert(name.clone());
                    } else {
                        self.erasable_non_react.remove(&name);
                    }
                    if d.has_erasable_react_str {
                        self.erasable_react_str.insert(name.clone());
                    } else {
                        self.erasable_react_str.remove(&name);
                    }
                    if d.has_react_memo_marker {
                        self.react_memo_markers.insert(name.clone());
                    } else {
                        self.react_memo_markers.remove(&name);
                    }
                    if !self.universe_by_item.contains_key(&name) {
                        if let Some(u_idx) = clone_src
                            .as_ref()
                            .and_then(|src| self.universe_by_item.get(src).copied())
                        {
                            self.universe_by_item.insert(name, u_idx);
                        } else if let Some(u_idx) = table
                            .get(&name)
                            .and_then(extract_linked_interns_arc)
                            .and_then(|arc| lookup_known_u_idx(&self.known_interns_raw, &arc))
                        {
                            self.universe_by_item.insert(name, u_idx);
                        }
                    }
                }
            }

            // Recompute `non_fn_digest` only if an item in `to_compute` is currently a non-Fn item
            // or was previously hashed in `non_fn_state` (so newly added `Ok` ABI clones and
            // in-place `Ok` rewrites skip redundant non-Fn hashing).
            let recompute_non_fn = to_compute.iter().any(|name| {
                let now_ok_with_ins = rewritten_funcs.get(name).is_some_and(Result::is_ok)
                    && table.get(name).and_then(|it| it.jir.interns()).is_some();
                if now_ok_with_ins {
                    self.non_fn_state.contains(name)
                } else {
                    table.contains_key(name) || self.non_fn_state.contains(name)
                }
            });
            if !to_compute.is_empty() || recompute_non_fn {
                self.add_or_update_items_with_cache(
                    &to_compute,
                    table,
                    rewritten_funcs,
                    recompute_non_fn,
                    Some(cache),
                );
            }

            // Populate `part_post_abi_digests` for any missed cacheable groups.
            for (group_key, names, expected_flat, expected_target_sigs) in pending_group_inserts {
                let mut fns = BTreeMap::new();
                let mut interns_pool: Vec<(Arc<Interns>, Option<Hash128>)> = Vec::new();
                let mut fn_interns_idx: Vec<(JsName, u32)> = Vec::with_capacity(names.len());
                let mut all_ok = true;
                for name in names {
                    let (Some(&ex), Some(&rw), Some(&lrw), Some(&tt), Some(arc)) = (
                        self.exact.get(&name),
                        self.raw_id.get(&name),
                        self.local_raw_id.get(&name),
                        self.type_table_by_fn.get(&name),
                        table.get(&name).and_then(extract_linked_interns_arc),
                    ) else {
                        all_ok = false;
                        break;
                    };
                    let pool_idx = if let Some(pos) =
                        interns_pool.iter().position(|(a, _)| Arc::ptr_eq(a, &arc))
                    {
                        pos as u32
                    } else {
                        let pos = interns_pool.len() as u32;
                        let raw_opt = lookup_known_raw_ins(&self.known_interns_raw, &arc);
                        interns_pool.push((arc, raw_opt));
                        pos
                    };
                    fn_interns_idx.push((name.clone(), pool_idx));
                    fns.insert(
                        name.clone(),
                        CachedStageFnDigest {
                            exact: ex,
                            raw: rw,
                            local_raw: lrw,
                            fn_types: tt,
                            has_erasable_non_react: self.erasable_non_react.contains(&name),
                            has_erasable_react_str: self.erasable_react_str.contains(&name),
                            has_react_memo_marker: self.react_memo_markers.contains(&name),
                        },
                    );
                }
                if all_ok && !fns.is_empty() {
                    cache.insert_part_post_abi_digests(
                        group_key,
                        Arc::new(CachedPartitionPostAbiDigests {
                            fns,
                            expected_flat,
                            expected_target_sigs,
                            interns_pool,
                            fn_interns_idx,
                        }),
                    );
                }
            }

            self
        })
    }

    /// Snapshots a single function's full cached digest bundle from `self` (`exact`, `raw`,
    /// `local_raw`, `fn_types`, and erasable/marker flags).
    pub(crate) fn snapshot_fn_digest(&self, name: &JsName) -> Option<CachedStageFnDigest> {
        Some(CachedStageFnDigest {
            exact: *self.exact.get(name)?,
            raw: *self.raw_id.get(name)?,
            local_raw: *self.local_raw_id.get(name)?,
            fn_types: *self.type_table_by_fn.get(name)?,
            has_erasable_non_react: self.erasable_non_react.contains(name),
            has_erasable_react_str: self.erasable_react_str.contains(name),
            has_react_memo_marker: self.react_memo_markers.contains(name),
        })
    }

    /// Applies precomputed per-function digests (e.g. from a `b1_install_fat_region` or
    /// `b1_react_memo` cache hit) and incrementally updates any remaining `touched` functions plus
    /// optional `non_fn_digest`.
    #[cfg(test)]
    pub(crate) fn apply_precomputed_and_update<F: Borrow<Func> + Sync>(
        &mut self,
        precomputed: &BTreeMap<JsName, CachedStageFnDigest>,
        touched: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        recompute_non_fn: bool,
    ) {
        self.apply_precomputed_and_update_with_cache(
            precomputed,
            touched,
            table,
            funcs,
            recompute_non_fn,
            None,
        );
    }

    pub(crate) fn apply_precomputed_and_update_with_cache<F: Borrow<Func> + Sync>(
        &mut self,
        precomputed: &BTreeMap<JsName, CachedStageFnDigest>,
        touched: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        recompute_non_fn: bool,
        ram_cache: Option<&PostOB1MemCache>,
    ) {
        if !precomputed.is_empty() {
            self.lazy_equiv = None;
            self.all_universes_cache = OnceLock::new();
            self.live_universes_cache = OnceLock::new();
            let exact_map = Arc::make_mut(&mut self.exact);
            let raw_map = Arc::make_mut(&mut self.raw_id);
            let local_raw_map = Arc::make_mut(&mut self.local_raw_id);
            for (name, &d) in precomputed {
                exact_map.insert(name.clone(), d.exact);
                self.type_table_by_fn.insert(name.clone(), d.fn_types);
                if d.has_erasable_non_react {
                    self.erasable_non_react.insert(name.clone());
                } else {
                    self.erasable_non_react.remove(name);
                }
                if d.has_erasable_react_str {
                    self.erasable_react_str.insert(name.clone());
                } else {
                    self.erasable_react_str.remove(name);
                }
                if d.has_react_memo_marker {
                    self.react_memo_markers.insert(name.clone());
                } else {
                    self.react_memo_markers.remove(name);
                }
                let mut live_raw_ins: Option<Hash128> = None;
                if let Some(item) = table.get(name) {
                    if let Some(arc) = extract_linked_interns_arc(item) {
                        let u_idx =
                            if let Some(idx) = lookup_known_u_idx(&self.known_interns_raw, &arc) {
                                live_raw_ins = lookup_known_raw_ins(&self.known_interns_raw, &arc);
                                idx
                            } else if let Some((u, r_opt)) =
                                ram_cache.and_then(|c| c.get_universe_by_arc(&arc))
                            {
                                let idx = Self::intern_universe_in(&mut self.universes, &u);
                                live_raw_ins = r_opt;
                                register_known_interns(
                                    &mut self.known_interns_raw,
                                    Arc::clone(&arc),
                                    idx,
                                    r_opt,
                                );
                                idx
                            } else if self.has_raw_ids {
                                let (u, r) = build_universe_and_raw_only(&arc);
                                if let Some(c) = ram_cache {
                                    c.insert_universe_by_arc(Arc::clone(&arc), u.clone(), Some(r));
                                }
                                let idx = Self::intern_universe_in(&mut self.universes, &u);
                                register_known_interns(
                                    &mut self.known_interns_raw,
                                    Arc::clone(&arc),
                                    idx,
                                    Some(r),
                                );
                                live_raw_ins = Some(r);
                                idx
                            } else {
                                let u = build_universe_only(&arc, false);
                                if let Some(c) = ram_cache {
                                    c.insert_universe_by_arc(Arc::clone(&arc), u.clone(), None);
                                }
                                let idx = Self::intern_universe_in(&mut self.universes, &u);
                                register_known_interns(
                                    &mut self.known_interns_raw,
                                    Arc::clone(&arc),
                                    idx,
                                    None,
                                );
                                idx
                            };
                        if self.has_raw_ids && live_raw_ins.is_none() {
                            let r = hash_interns_raw_only(&arc);
                            if let Some(c) = ram_cache {
                                c.insert_universe_by_arc(
                                    Arc::clone(&arc),
                                    self.universes[u_idx as usize].clone(),
                                    Some(r),
                                );
                            }
                            register_known_interns(
                                &mut self.known_interns_raw,
                                arc,
                                u_idx,
                                Some(r),
                            );
                            live_raw_ins = Some(r);
                        }
                        self.universe_by_item.insert(name.clone(), u_idx);
                    } else if let Some(ins) = item.jir.interns() {
                        if self.has_raw_ids {
                            let (u, r) = build_universe_and_raw_only(ins);
                            let idx = Self::intern_universe_in(&mut self.universes, &u);
                            self.universe_by_item.insert(name.clone(), idx);
                            live_raw_ins = Some(r);
                        } else if !self.universe_by_item.contains_key(name) {
                            let u = build_universe_only(ins, false);
                            let idx = Self::intern_universe_in(&mut self.universes, &u);
                            self.universe_by_item.insert(name.clone(), idx);
                        }
                    }
                }
                if self.has_raw_ids {
                    let rw = match live_raw_ins {
                        Some(ri) => {
                            combine_hash(b"mires.post_o_cache.fn_raw.v3\0", d.local_raw, ri)
                        }
                        None => d.raw,
                    };
                    raw_map.insert(name.clone(), rw);
                    local_raw_map.insert(name.clone(), d.local_raw);
                }
            }
        }
        if !touched.is_empty() || recompute_non_fn {
            self.add_or_update_items_with_cache(touched, table, funcs, recompute_non_fn, ram_cache);
        }
    }

    fn intern_universe_in(universes: &mut Vec<UniverseTypeTable>, u: &UniverseTypeTable) -> u32 {
        for (idx, existing) in universes.iter().enumerate() {
            if existing.header_hash == u.header_hash && existing.full_canon == u.full_canon {
                return idx as u32;
            }
        }
        let idx = universes.len() as u32;
        universes.push(u.clone());
        idx
    }

    /// Incrementally updates digests for only the functions in `touched` after an in-place rewrite
    /// pass (O(|touched|) instead of re-hashing all functions).
    pub(crate) fn update_touched<F: Borrow<Func> + Sync>(
        &mut self,
        touched: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
    ) {
        self.add_or_update_items_with_cache(touched, table, funcs, false, None);
    }

    pub(crate) fn update_touched_with_cache<F: Borrow<Func> + Sync>(
        &mut self,
        touched: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        ram_cache: Option<&PostOB1MemCache>,
    ) {
        self.add_or_update_items_with_cache(touched, table, funcs, false, ram_cache);
    }

    /// Incrementally adds/updates items (e.g., adapters inserted by `fat_region` /
    /// `host_str_region`) and optionally recomputes `non_fn_digest` without re-hashing existing
    /// functions or rebuilding `PrehashedInterns` for unchanged `Interns`.
    pub(crate) fn add_or_update_items<F: Borrow<Func> + Sync>(
        &mut self,
        touched: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        recompute_non_fn: bool,
    ) {
        self.add_or_update_items_with_cache(touched, table, funcs, recompute_non_fn, None);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "fast incremental digest update reusing Arc::ptr_eq raw_ins and avoiding redundant PrehashedInterns builds"
    )]
    pub(crate) fn add_or_update_items_with_cache<F: Borrow<Func> + Sync>(
        &mut self,
        touched: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        recompute_non_fn: bool,
        ram_cache: Option<&PostOB1MemCache>,
    ) {
        if touched.is_empty() && !recompute_non_fn {
            return;
        }
        self.all_universes_cache = OnceLock::new();
        self.live_universes_cache = OnceLock::new();
        let exact_map = Arc::make_mut(&mut self.exact);
        let raw_map = Arc::make_mut(&mut self.raw_id);
        let local_raw_map = Arc::make_mut(&mut self.local_raw_id);
        let mut equiv_map = self
            .lazy_equiv
            .take()
            .map(|arc| Arc::try_unwrap(arc).unwrap_or_else(|shared| (*shared).clone()));
        let need_raw = self.has_raw_ids;

        // 1. Partition `touched` into removals vs active Fn work, and count how many active Fn
        //    updates share each unique `Interns`.
        let mut pending_known_registers: Vec<(Arc<Interns>, u32, Option<Hash128>)> = Vec::new();
        {
            let mut active_work: Vec<(&JsName, &LinkItem, &Func, &Interns)> = Vec::new();
            let mut count_by_ik: BTreeMap<InternsKey<'_>, (&Interns, usize)> = BTreeMap::new();
            let mut known_by_ik: BTreeMap<InternsKey<'_>, (u32, Option<Hash128>)> = BTreeMap::new();
            for (arc, u_idx, raw_opt) in &self.known_interns_raw {
                known_by_ik.insert(InternsKey::of(arc.as_ref()), (*u_idx, *raw_opt));
            }

            let mut arc_by_ik: BTreeMap<InternsKey<'_>, Arc<Interns>> = BTreeMap::new();
            for name in touched {
                let Some(item) = table.get(name) else {
                    exact_map.remove(name);
                    raw_map.remove(name);
                    local_raw_map.remove(name);
                    self.type_table_by_fn.remove(name);
                    self.universe_by_item.remove(name);
                    self.declined_fns.remove(name);
                    self.erasable_non_react.remove(name);
                    self.erasable_react_str.remove(name);
                    self.react_memo_markers.remove(name);
                    if let Some(ref mut eq) = equiv_map {
                        eq.remove(name);
                    }
                    if !recompute_non_fn && self.non_fn_state.contains(name) {
                        let nfs = Arc::make_mut(&mut self.non_fn_state);
                        nfs.universe_by_item.remove(name);
                        nfs.no_interns_items.remove(name);
                        nfs.rebuild_used_u_idxs();
                    }
                    continue;
                };
                let Some(interns) = item.jir.interns() else {
                    exact_map.remove(name);
                    raw_map.remove(name);
                    local_raw_map.remove(name);
                    self.type_table_by_fn.remove(name);
                    self.universe_by_item.remove(name);
                    if funcs.contains_key(name) {
                        self.declined_fns.insert(name.clone());
                    } else {
                        self.declined_fns.remove(name);
                    }
                    self.erasable_non_react.remove(name);
                    self.erasable_react_str.remove(name);
                    self.react_memo_markers.remove(name);
                    if let Some(ref mut eq) = equiv_map {
                        eq.remove(name);
                    }
                    continue;
                };
                let ik = InternsKey::of(interns);
                if let std::collections::btree_map::Entry::Vacant(e) = arc_by_ik.entry(ik) {
                    if let Some(arc) = extract_linked_interns_arc(item) {
                        e.insert(arc);
                    }
                }
                let Some(Ok(f)) = funcs.get(name) else {
                    // Still ensure `universe_by_item` is tracked for non-Fn/declined items with Interns.
                    let u_idx = match known_by_ik.get(&ik).copied() {
                        Some((idx, _)) => idx,
                        None => {
                            let cached_u = arc_by_ik
                                .get(&ik)
                                .and_then(|arc| ram_cache.and_then(|c| c.get_universe_by_arc(arc)));
                            let (u, raw_opt) = match cached_u {
                                Some((u, r)) => (u, r),
                                None => {
                                    let u = build_universe_only(interns, false);
                                    if let (Some(c), Some(arc)) = (ram_cache, arc_by_ik.get(&ik)) {
                                        c.insert_universe_by_arc(Arc::clone(arc), u.clone(), None);
                                    }
                                    (u, None)
                                }
                            };
                            let idx = Self::intern_universe_in(&mut self.universes, &u);
                            known_by_ik.insert(ik, (idx, raw_opt));
                            if let Some(arc) = arc_by_ik.get(&ik) {
                                pending_known_registers.push((Arc::clone(arc), idx, raw_opt));
                            }
                            idx
                        }
                    };
                    self.universe_by_item.insert(name.clone(), u_idx);
                    if funcs.contains_key(name) {
                        self.declined_fns.insert(name.clone());
                    } else {
                        self.declined_fns.remove(name);
                    }
                    exact_map.remove(name);
                    raw_map.remove(name);
                    local_raw_map.remove(name);
                    self.type_table_by_fn.remove(name);
                    self.erasable_non_react.remove(name);
                    self.erasable_react_str.remove(name);
                    self.react_memo_markers.remove(name);
                    if let Some(ref mut eq) = equiv_map {
                        eq.remove(name);
                    }
                    continue;
                };
                self.declined_fns.remove(name);
                if !recompute_non_fn && self.non_fn_state.contains(name) {
                    let nfs = Arc::make_mut(&mut self.non_fn_state);
                    nfs.universe_by_item.remove(name);
                    nfs.no_interns_items.remove(name);
                    nfs.rebuild_used_u_idxs();
                }
                count_by_ik.entry(ik).or_insert((interns, 0)).1 += 1;
                active_work.push((name, item, f.borrow(), interns));
            }

            // 2. Build `PrehashedInterns` ONLY for `Interns` shared by >= 16 touched functions
            //    (reusing already-known `raw_ins` to skip re-hashing strings/bytes/sigs); for
            //    smaller batches reuse cached `raw_ins` via `known_by_ik` / `universe_by_arc` or
            //    compute `raw_ins` once.
            let mut local_prehashed: BTreeMap<InternsKey<'_>, PrehashedInterns> = BTreeMap::new();
            let mut prehash_tasks: Vec<(InternsKey<'_>, &Interns, Option<Hash128>)> = Vec::new();
            let mut lightweight_tasks: Vec<(InternsKey<'_>, &Interns, bool, bool)> = Vec::new();
            for (ik, (ins, cnt)) in count_by_ik {
                if cnt >= 16 {
                    let existing_raw = if need_raw {
                        known_by_ik.get(&ik).and_then(|&(_, r)| r).or_else(|| {
                            arc_by_ik
                                .get(&ik)
                                .and_then(|arc| ram_cache.and_then(|c| c.get_universe_by_arc(arc)))
                                .and_then(|(_, r)| r)
                        })
                    } else {
                        None
                    };
                    prehash_tasks.push((ik, ins, existing_raw));
                } else {
                    let (have_u, have_raw) = match known_by_ik.get(&ik) {
                        Some((_, Some(_))) => (true, true),
                        Some((_, None)) => (true, !need_raw),
                        None => (false, !need_raw),
                    };
                    if !have_u || !have_raw {
                        lightweight_tasks.push((ik, ins, !have_u, !have_raw));
                    }
                }
            }
            if !prehash_tasks.is_empty() {
                let built = if prehash_tasks.len() > 1 && crate::par::num_threads() > 1 {
                    crate::par::map_owned(prehash_tasks, |(ik, ins, existing_raw)| {
                        let mut pre =
                            PrehashedInterns::build(ins, need_raw && existing_raw.is_none(), false);
                        if let Some(r) = existing_raw {
                            pre.raw_ins = r;
                        }
                        (ik, pre)
                    })
                } else {
                    let allow = prehash_tasks.len() <= 1;
                    prehash_tasks
                        .into_iter()
                        .map(|(ik, ins, existing_raw)| {
                            let mut pre = PrehashedInterns::build(
                                ins,
                                need_raw && existing_raw.is_none(),
                                allow,
                            );
                            if let Some(r) = existing_raw {
                                pre.raw_ins = r;
                            }
                            (ik, pre)
                        })
                        .collect()
                };
                for (ik, pre) in built {
                    let u_idx = Self::intern_universe_in(&mut self.universes, &pre.universe);
                    let raw_opt = need_raw.then_some(pre.raw_ins);
                    if let (Some(c), Some(arc)) = (ram_cache, arc_by_ik.get(&ik)) {
                        c.insert_universe_by_arc(Arc::clone(arc), pre.universe.clone(), raw_opt);
                    }
                    known_by_ik.insert(ik, (u_idx, raw_opt));
                    local_prehashed.insert(ik, pre);
                }
            }
            for (ik, ins, need_u, need_r) in lightweight_tasks {
                let prev_u = known_by_ik.get(&ik).map(|&(idx, _)| idx);
                if let (Some(c), Some(arc)) = (ram_cache, arc_by_ik.get(&ik)) {
                    if let Some((u, r_opt)) = c.get_universe_by_arc(arc) {
                        if !need_r || r_opt.is_some() {
                            let idx = prev_u.unwrap_or_else(|| {
                                Self::intern_universe_in(&mut self.universes, &u)
                            });
                            known_by_ik.insert(ik, (idx, r_opt));
                            continue;
                        }
                    }
                }
                let (u_idx, raw_opt) = if need_r {
                    let (u, r) = build_universe_and_raw_only(ins);
                    if let (Some(c), Some(arc)) = (ram_cache, arc_by_ik.get(&ik)) {
                        c.insert_universe_by_arc(Arc::clone(arc), u.clone(), Some(r));
                    }
                    let idx =
                        prev_u.unwrap_or_else(|| Self::intern_universe_in(&mut self.universes, &u));
                    (idx, Some(r))
                } else if need_u {
                    let u = build_universe_only(ins, false);
                    if let (Some(c), Some(arc)) = (ram_cache, arc_by_ik.get(&ik)) {
                        c.insert_universe_by_arc(Arc::clone(arc), u.clone(), None);
                    }
                    let idx = Self::intern_universe_in(&mut self.universes, &u);
                    (idx, None)
                } else {
                    continue;
                };
                known_by_ik.insert(ik, (u_idx, raw_opt));
            }

            // Register `universe_by_item` & `known_interns_raw` for active work.
            let mut registered_active_iks: BTreeSet<InternsKey<'_>> = BTreeSet::new();
            for &(name, _, _, interns) in &active_work {
                let ik = InternsKey::of(interns);
                if let Some(&(u_idx, raw_opt)) = known_by_ik.get(&ik) {
                    self.universe_by_item.insert(name.clone(), u_idx);
                    if registered_active_iks.insert(ik) {
                        if let Some(arc) = arc_by_ik.get(&ik) {
                            pending_known_registers.push((Arc::clone(arc), u_idx, raw_opt));
                        }
                    }
                }
            }

            // 3. Recompute digests for `active_work` (in parallel when > 16).
            if !active_work.is_empty() {
                let run_chunk = |chunk: &[(&JsName, &LinkItem, &Func, &Interns)]| {
                    let mut scratch = TypeWalkScratch::new();
                    let mut out = Vec::with_capacity(chunk.len());
                    for &(name, item, func, interns) in chunk {
                        let ik = InternsKey::of(interns);
                        let d = if let Some(pre) = local_prehashed.get(&ik) {
                            compute_fn_exact_and_raw(
                                name,
                                item,
                                func,
                                interns,
                                pre,
                                need_raw,
                                &mut scratch,
                            )
                        } else {
                            let known_raw = known_by_ik.get(&ik).and_then(|&(_, r)| r);
                            compute_fn_exact_and_raw_single_with_raw_ins(
                                name, item, func, interns, need_raw, known_raw,
                            )
                        };
                        out.push(d);
                    }
                    out
                };
                let computed = if active_work.len() > 16 && crate::par::num_threads() > 1 {
                    let chunk_size =
                        (active_work.len() / (crate::par::num_threads() * 4)).clamp(16, 64);
                    let chunks: Vec<&[(&JsName, &LinkItem, &Func, &Interns)]> =
                        active_work.chunks(chunk_size).collect();
                    crate::par::map(&chunks, |c| run_chunk(c))
                        .into_iter()
                        .flatten()
                        .collect()
                } else {
                    run_chunk(&active_work)
                };
                for (&(name, item, func, interns), d) in active_work.iter().zip(computed) {
                    exact_map.insert(name.clone(), d.exact);
                    if let Some(rw) = d.raw {
                        raw_map.insert(name.clone(), rw);
                    }
                    if let Some(lrw) = d.local_raw {
                        local_raw_map.insert(name.clone(), lrw);
                    }
                    if d.has_erasable_non_react {
                        self.erasable_non_react.insert(name.clone());
                    } else {
                        self.erasable_non_react.remove(name);
                    }
                    if d.has_erasable_react_str {
                        self.erasable_react_str.insert(name.clone());
                    } else {
                        self.erasable_react_str.remove(name);
                    }
                    if d.has_react_memo_marker {
                        self.react_memo_markers.insert(name.clone());
                    } else {
                        self.react_memo_markers.remove(name);
                    }
                    self.type_table_by_fn.insert(name.clone(), d.fn_types);
                    if let Some(ref mut eq) = equiv_map {
                        let eq_h = if d.has_erasable_non_react {
                            compute_non_react_equiv_hash_with_table(
                                name,
                                item,
                                func,
                                interns,
                                d.fn_types,
                                Some(table),
                            )
                        } else {
                            exact_as_non_react_equiv(d.exact)
                        };
                        eq.insert(name.clone(), eq_h);
                    }
                }
            }
            if let Some(eq) = equiv_map {
                self.lazy_equiv = Some(Arc::new(eq));
            }

            // 4. Recompute `non_fn_digest` and `non_fn_state` without rebuilding `PrehashedInterns`
            //    for unchanged tables.
            if recompute_non_fn {
                let mut non_fn_universes: Vec<UniverseTypeTable> = Vec::new();
                let mut nf_slot_by_canon: BTreeMap<(Hash128, Hash128), u32> = BTreeMap::new();
                let mut non_fn_universe_by_item: BTreeMap<JsName, u32> = BTreeMap::new();
                let mut non_fn_no_interns: BTreeSet<JsName> = BTreeSet::new();
                let mut non_fn_entries: Vec<NonFnWorkEntry<'_>> = Vec::new();
                let mut rebuilt_declined: BTreeSet<JsName> = BTreeSet::new();
                for (k, item) in table {
                    let fn_entry = funcs.get(k);
                    if fn_entry.is_some_and(Result::is_ok) && item.jir.interns().is_some() {
                        continue;
                    }
                    self.universe_by_item.remove(k);
                    if fn_entry.is_some() {
                        rebuilt_declined.insert(k.clone());
                    }
                    let mut u_full_canon = None;
                    if let Some(interns) = item.jir.interns() {
                        let ik = InternsKey::of(interns);
                        let u_ref: UniverseTypeTable = if let Some(&(idx, _)) = known_by_ik.get(&ik)
                        {
                            self.universes[idx as usize].clone()
                        } else if let Some(&nf_idx) = self.non_fn_state.universe_by_item.get(k) {
                            let u = self.non_fn_state.universes[nf_idx as usize].clone();
                            let fn_idx = Self::intern_universe_in(&mut self.universes, &u);
                            known_by_ik.insert(ik, (fn_idx, None));
                            u
                        } else {
                            let arc_opt = extract_linked_interns_arc(item);
                            let (u, raw_opt) = match arc_opt
                                .as_ref()
                                .and_then(|arc| ram_cache.and_then(|c| c.get_universe_by_arc(arc)))
                            {
                                Some((u, r)) => (u, r),
                                None => {
                                    let u = build_universe_only(interns, false);
                                    if let (Some(c), Some(arc)) = (ram_cache, arc_opt.as_ref()) {
                                        c.insert_universe_by_arc(Arc::clone(arc), u.clone(), None);
                                    }
                                    (u, None)
                                }
                            };
                            let fn_idx = Self::intern_universe_in(&mut self.universes, &u);
                            known_by_ik.insert(ik, (fn_idx, raw_opt));
                            if let Some(arc) = arc_opt {
                                pending_known_registers.push((arc, fn_idx, raw_opt));
                            }
                            u
                        };
                        u_full_canon = Some(u_ref.full_canon);
                        let nf_slot = *nf_slot_by_canon
                            .entry((u_ref.header_hash, u_ref.full_canon))
                            .or_insert_with(|| {
                                let idx = non_fn_universes.len() as u32;
                                non_fn_universes.push(u_ref);
                                idx
                            });
                        non_fn_universe_by_item.insert(k.clone(), nf_slot);
                    } else {
                        non_fn_no_interns.insert(k.clone());
                    }
                    non_fn_entries.push(NonFnWorkEntry {
                        name: k,
                        item: Some(item),
                        had_declined_func: fn_entry.is_some(),
                        u_full_canon,
                    });
                }
                let non_fn_digest = hash_non_fn_entries_parallel(
                    &non_fn_entries,
                    &local_prehashed,
                    ram_cache,
                    false,
                );
                let mut state = NonFnUniverseState {
                    non_fn_digest,
                    universes: non_fn_universes,
                    universe_by_item: non_fn_universe_by_item,
                    used_u_idxs: Vec::new(),
                    no_interns_items: non_fn_no_interns,
                };
                state.rebuild_used_u_idxs();
                self.non_fn_digest = non_fn_digest;
                self.non_fn_state = Arc::new(state);
                self.declined_fns = rebuilt_declined;
            }
        }
        for (arc, u_idx, raw_opt) in pending_known_registers {
            register_known_interns(&mut self.known_interns_raw, arc, u_idx, raw_opt);
        }
    }

    pub(crate) fn exact_of(&self, name: &JsName) -> Option<Hash128> {
        self.exact.get(name).copied()
    }

    pub(crate) fn raw_of(&self, name: &JsName) -> Option<Hash128> {
        self.raw_id.get(name).copied()
    }

    pub(crate) fn local_raw_of(&self, name: &JsName) -> Option<Hash128> {
        self.local_raw_id.get(name).copied()
    }

    /// Returns `true` if any function in `live` carries a React memoization marker (fail-closed
    /// superset of `opt::react_memo::scan_presence`), allowing non-React programs to skip
    /// `b1_react_memo` hashing and probing in O(1).
    pub(crate) fn has_any_react_memo_marker(&self, live: &BTreeSet<JsName>) -> bool {
        !self.react_memo_markers.is_empty()
            && self.react_memo_markers.iter().any(|n| live.contains(n))
    }

    /// Memoized [`Self::universes_digest`] keyed by a precomputed digest of `live` (`live_digest`),
    /// invalidated automatically on every stage mutation.
    pub(crate) fn universes_digest_cached(
        &self,
        live: &BTreeSet<JsName>,
        live_digest: Hash128,
    ) -> Hash128 {
        let &(cached_key, cached_val) = self
            .live_universes_cache
            .get_or_init(|| (live_digest, self.universes_digest(live)));
        if cached_key == live_digest {
            cached_val
        } else {
            self.universes_digest(live)
        }
    }

    /// Returns `raw_id[name]` if precomputed, or lazily computes it for a single function.
    #[cfg(test)]
    pub(crate) fn compute_raw_for_fn<F: Borrow<Func>>(
        &self,
        name: &JsName,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
    ) -> Option<Hash128> {
        if let Some(&rw) = self.raw_id.get(name) {
            return Some(rw);
        }
        let item = table.get(name)?;
        let func = funcs.get(name)?.as_ref().ok()?.borrow();
        let interns = item.jir.interns()?;
        compute_fn_exact_and_raw_single(name, item, func, interns, true).raw
    }

    /// Computes a deterministic deduplicated-union `TypeTable` digest over all unique `Interns`
    /// universes referenced by `live` (plus `self.non_fn_digest`), failing closed on any
    /// conflicting `TypeId` descriptor or header (`sentinel_none` / `err_box_ctor`) across
    /// universes.
    ///
    /// When `Interns_B ⊆ Interns_A` (e.g., after a `phase_o_partial_hit` where `work_set` gets
    /// fresh `Interns_B` while `keep_set` retains `Interns_A`), the union digest is bit-identical
    /// to `(Interns_A)` alone.
    pub(crate) fn universes_digest(&self, live: &BTreeSet<JsName>) -> Hash128 {
        let mut h = Hasher128::new();
        h.write(b"mires.post_o_cache.universes.v2\0");
        h.write(&self.non_fn_digest.to_bytes());
        let mut fn_seen = vec![false; self.universes.len()];
        let mut nf_seen = vec![false; self.non_fn_state.universes.len()];
        let mut u_refs: Vec<&UniverseTypeTable> = Vec::new();
        let mut missing_count = 0u64;
        for name in live {
            if let Some(&u_idx) = self.universe_by_item.get(name) {
                let i = u_idx as usize;
                if !fn_seen[i] {
                    fn_seen[i] = true;
                    u_refs.push(&self.universes[i]);
                }
            } else if let Some(&u_idx) = self.non_fn_state.universe_by_item.get(name) {
                let i = u_idx as usize;
                if !nf_seen[i] {
                    nf_seen[i] = true;
                    u_refs.push(&self.non_fn_state.universes[i]);
                }
            } else {
                missing_count += 1;
                hash_str_lp(&mut h, name.as_str());
            }
        }
        h.write(&missing_count.to_le_bytes());
        let union_h = compute_union_universes_digest(&u_refs);
        h.write(&union_h.to_bytes());
        h.finish()
    }

    /// Computes the deduplicated-union `TypeTable` digest across all universes active in this stage
    /// (plus `self.non_fn_digest`), for whole-table B1 passes (`post_o_heap`, `fat_region`,
    /// `host_str_region`, `post_prune_drops`), memoized until the next mutation.
    pub(crate) fn all_universes_digest(&self) -> Hash128 {
        *self.all_universes_cache.get_or_init(|| {
            let mut h = Hasher128::new();
            h.write(b"mires.post_o_cache.all_universes.v1\0");
            h.write(&self.non_fn_digest.to_bytes());
            let mut fn_seen = vec![false; self.universes.len()];
            let mut u_refs: Vec<&UniverseTypeTable> =
                Vec::with_capacity(self.universes.len() + self.non_fn_state.used_u_idxs.len());
            for &u_idx in self.universe_by_item.values() {
                let i = u_idx as usize;
                if !fn_seen[i] {
                    fn_seen[i] = true;
                    u_refs.push(&self.universes[i]);
                }
            }
            for &u_idx in &self.non_fn_state.used_u_idxs {
                u_refs.push(&self.non_fn_state.universes[u_idx as usize]);
            }
            let union_h = compute_union_universes_digest(&u_refs);
            h.write(&union_h.to_bytes());
            h.finish()
        })
    }

    /// Lazily computes the fail-closed non-React literal-blind equivalence hash for one changed
    /// function during snapshot probing.
    pub(crate) fn equiv_for_fn<F: Borrow<Func>>(
        &self,
        name: &JsName,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
    ) -> Option<Hash128> {
        if let Some(ref all_eq) = self.lazy_equiv {
            return all_eq.get(name).copied();
        }
        let ex = *self.exact.get(name)?;
        if !self.erasable_non_react.contains(name) {
            return Some(exact_as_non_react_equiv(ex));
        }
        let item = table.get(name)?;
        let func = funcs.get(name)?.as_ref().ok()?.borrow();
        let interns = item.jir.interns()?;
        let fn_ty = *self.type_table_by_fn.get(name)?;
        Some(compute_non_react_equiv_hash_with_table(
            name,
            item,
            func,
            interns,
            fn_ty,
            Some(table),
        ))
    }

    /// Like [`equiv_for_fn`], applying `opt::dead_static_once` soundness rules:
    /// - Thin-pointer scalar-reader callees (`eval_pure_scalar_reader_call` shape) preserve 100%
    ///   of scalar literals (still erasing safe non-marker display strings).
    /// - Functions referencing a `Static` run static-pointer tainting so any scalar flowing into
    ///   a `Call`/`Intrinsic`/`StoreThrough` alongside a static pointer fails closed, while
    ///   unrelated scalars (e.g. loop/signal constants alongside a promoted static table) remain
    ///   erasable!
    pub(crate) fn equiv_for_fn_dso<F: Borrow<Func>>(
        &self,
        name: &JsName,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
    ) -> Option<Hash128> {
        let ex = *self.exact.get(name)?;
        if !self.erasable_non_react.contains(name) {
            return Some(exact_as_non_react_equiv(ex));
        }
        let item = table.get(name)?;
        let func = funcs.get(name)?.as_ref().ok()?.borrow();
        let interns = item.jir.interns()?;
        let mode = dso_scalar_equiv_mode(func, interns);
        if mode != ScalarEquivMode::Standard {
            let fn_ty = *self.type_table_by_fn.get(name)?;
            return Some(compute_non_react_equiv_hash_inner(
                name,
                item,
                func,
                interns,
                fn_ty,
                Some(table),
                mode,
            ));
        }
        self.equiv_for_fn(name, table, funcs)
    }

    /// Computes equivalence hashes matching [`equiv_for_fn_dso`] for all functions in this stage
    /// (reusing [`get_or_compute_all_equiv_cached`] for non-static-sensitive functions and computing
    /// DSO-mode equivalence only for static-referencing / scalar-reader functions).
    pub(crate) fn get_or_compute_all_equiv_dso_cached<F: Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        ram_cache: Option<&PostOB1MemCache>,
    ) -> Arc<BTreeMap<JsName, Hash128>> {
        let base = self.get_or_compute_all_equiv_cached(table, funcs, ram_cache);
        let mut overrides: Vec<(JsName, Hash128)> = Vec::new();
        for name in &self.erasable_non_react {
            let (Some(item), Some(Ok(f)), Some(&fn_ty)) = (
                table.get(name),
                funcs.get(name),
                self.type_table_by_fn.get(name),
            ) else {
                continue;
            };
            let Some(interns) = item.jir.interns() else {
                continue;
            };
            let func = f.borrow();
            let mode = dso_scalar_equiv_mode(func, interns);
            if mode != ScalarEquivMode::Standard {
                let eq = compute_non_react_equiv_hash_inner(
                    name,
                    item,
                    func,
                    interns,
                    fn_ty,
                    Some(table),
                    mode,
                );
                overrides.push((name.clone(), eq));
            }
        }
        if overrides.is_empty() {
            return base;
        }
        let mut map = (*base).clone();
        for (name, eq) in overrides {
            map.insert(name, eq);
        }
        Arc::new(map)
    }

    /// Computes and memoizes equivalence hashes for all functions in this stage (only invoked on
    /// snapshot misses so warm hits pay zero cost for unchanged functions).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "convenience wrapper without PostOB1MemCache used in unit tests"
        )
    )]
    pub(crate) fn get_or_compute_all_equiv<F: Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
    ) -> Arc<BTreeMap<JsName, Hash128>> {
        self.get_or_compute_all_equiv_cached(table, funcs, None)
    }

    /// Like [`get_or_compute_all_equiv`], reusing cached `exact -> equiv` entries from `ram_cache`
    /// and zero-cost fast-pathing all functions without erasable constants.
    pub(crate) fn get_or_compute_all_equiv_cached<F: Borrow<Func> + Sync>(
        &mut self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        ram_cache: Option<&PostOB1MemCache>,
    ) -> Arc<BTreeMap<JsName, Hash128>> {
        if let Some(ref cached) = self.lazy_equiv {
            return Arc::clone(cached);
        }
        let mut map: BTreeMap<JsName, Hash128> = BTreeMap::new();
        let mut erasable_work: Vec<(&JsName, Hash128, Hash128)> =
            Vec::with_capacity(self.erasable_non_react.len());
        for (name, &ex) in self.exact.iter() {
            if self.erasable_non_react.contains(name) {
                if let Some(&tt) = self.type_table_by_fn.get(name) {
                    erasable_work.push((name, ex, tt));
                }
            } else {
                map.insert(name.clone(), exact_as_non_react_equiv(ex));
            }
        }
        if !erasable_work.is_empty() {
            let mut misses: Vec<(&JsName, Hash128, Hash128, Option<Hash128>)> = Vec::new();
            if let Some(cache) = ram_cache {
                let keyed_work: Vec<(&JsName, Hash128, Hash128, Option<Hash128>)> = erasable_work
                    .into_iter()
                    .map(|(name, ex, tt)| {
                        let cache_key = table
                            .get(name)
                            .and_then(|item| item.jir.interns())
                            .zip(funcs.get(name).and_then(|r| r.as_ref().ok()))
                            .map(|(ins, f)| non_react_equiv_cache_key(ex, f.borrow(), ins, table));
                        (name, ex, tt, cache_key)
                    })
                    .collect();
                let probe_keys: Vec<Hash128> =
                    keyed_work.iter().filter_map(|&(_, _, _, k)| k).collect();
                let hits = cache.get_fn_equiv_batch(&probe_keys);
                let mut hit_iter = hits.into_iter();
                for entry in keyed_work {
                    let hit = entry.3.and_then(|_| hit_iter.next().flatten());
                    if let Some(eq_h) = hit {
                        map.insert(entry.0.clone(), eq_h);
                    } else {
                        misses.push(entry);
                    }
                }
            } else {
                misses = erasable_work
                    .into_iter()
                    .map(|(name, ex, tt)| (name, ex, tt, None))
                    .collect();
            }
            if !misses.is_empty() {
                let compute_one =
                    |&(name, ex, tt, cache_key): &(&JsName, Hash128, Hash128, Option<Hash128>)| {
                        let (Some(item), Some(Ok(f))) = (table.get(name), funcs.get(name)) else {
                            return (name.clone(), cache_key, exact_as_non_react_equiv(ex), false);
                        };
                        let Some(interns) = item.jir.interns() else {
                            return (name.clone(), cache_key, exact_as_non_react_equiv(ex), false);
                        };
                        let eq = compute_non_react_equiv_hash_with_table(
                            name,
                            item,
                            f.borrow(),
                            interns,
                            tt,
                            Some(table),
                        );
                        (name.clone(), cache_key, eq, true)
                    };
                let computed: Vec<(JsName, Option<Hash128>, Hash128, bool)> =
                    if misses.len() > 16 && crate::par::num_threads() > 1 {
                        crate::par::map(&misses, compute_one)
                    } else {
                        misses.iter().map(compute_one).collect()
                    };
                let mut to_cache: Vec<(Hash128, Hash128)> = Vec::new();
                for (name, cache_key, eq, cacheable) in computed {
                    map.insert(name, eq);
                    if cacheable {
                        if let Some(key) = cache_key {
                            to_cache.push((key, eq));
                        }
                    }
                }
                if let Some(cache) = ram_cache {
                    if !to_cache.is_empty() {
                        cache.insert_fn_equiv_batch(to_cache);
                    }
                }
            }
        }
        let arc = Arc::new(map);
        self.lazy_equiv = Some(Arc::clone(&arc));
        arc
    }

    /// Precomputes `(universes_digest(live), Vec<(JsName, Option<Hash128>)>)` for all `live`
    /// functions without overrides so `ReactDigestState` can recompute `program_react_equiv_digest`
    /// after incremental per-component mutations in O(|live| flat slice + |overrides|).
    pub(crate) fn compute_base_react_equiv_entries<F: Borrow<Func> + Sync>(
        &self,
        live: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        ram_cache: Option<&PostOB1MemCache>,
    ) -> (Hash128, Vec<(JsName, Option<Hash128>)>) {
        let universes_d = self.universes_digest(live);
        let mut resolved: Vec<(JsName, Option<Hash128>)> = Vec::with_capacity(live.len());
        let mut to_probe: Vec<(usize, &JsName, Hash128, Hash128)> = Vec::new();
        for name in live {
            if let Some(&ex) = self.exact.get(name) {
                if self.erasable_react_str.contains(name) {
                    if let Some(&tt) = self.type_table_by_fn.get(name) {
                        let pos = resolved.len();
                        resolved.push((name.clone(), None));
                        to_probe.push((pos, name, ex, tt));
                    } else {
                        resolved.push((name.clone(), Some(exact_as_react_equiv(ex))));
                    }
                } else {
                    resolved.push((name.clone(), Some(exact_as_react_equiv(ex))));
                }
            } else {
                resolved.push((name.clone(), None));
            }
        }
        if !to_probe.is_empty() {
            let mut misses: Vec<(usize, &JsName, Hash128, Hash128)> = Vec::new();
            if let Some(cache) = ram_cache {
                let probe_keys: Vec<Hash128> = to_probe.iter().map(|&(_, _, ex, _)| ex).collect();
                let hits = cache.get_react_fn_equiv_batch(&probe_keys);
                for (entry, hit) in to_probe.into_iter().zip(hits) {
                    if let Some(eq_h) = hit {
                        resolved[entry.0].1 = Some(eq_h);
                    } else {
                        misses.push(entry);
                    }
                }
            } else {
                misses = to_probe;
            }
            if !misses.is_empty() {
                let compute_one = |&(pos, name, ex, tt): &(usize, &JsName, Hash128, Hash128)| {
                    let (Some(item), Some(Ok(f))) = (table.get(name), funcs.get(name)) else {
                        return (pos, ex, exact_as_react_equiv(ex));
                    };
                    let Some(interns) = item.jir.interns() else {
                        return (pos, ex, exact_as_react_equiv(ex));
                    };
                    let eq = compute_react_equiv_hash(name, item, f.borrow(), interns, tt);
                    (pos, ex, eq)
                };
                let computed: Vec<(usize, Hash128, Hash128)> =
                    if misses.len() > 16 && crate::par::num_threads() > 1 {
                        crate::par::map(&misses, compute_one)
                    } else {
                        misses.iter().map(compute_one).collect()
                    };
                let mut to_cache: Vec<(Hash128, Hash128)> = Vec::new();
                for (pos, ex, eq) in computed {
                    resolved[pos].1 = Some(eq);
                    if ram_cache.is_some() {
                        to_cache.push((ex, eq));
                    }
                }
                if let Some(cache) = ram_cache {
                    if !to_cache.is_empty() {
                        cache.insert_react_fn_equiv_batch(to_cache);
                    }
                }
            }
        }
        (universes_d, resolved)
    }

    /// Computes a single deterministic digest over all `live` functions' fail-closed React
    /// display-text equivalence hashes (reusing cached `exact -> react_equiv` entries and
    /// zero-cost fast-pathing functions without erasable display strings).
    ///
    /// `overrides` carries fresh `(exact, raw, tt_canon, has_erasable_react_str)` tuples for any
    /// functions modified in-place by earlier sub-passes of `react_memo` without cloning `self`.
    pub(crate) fn program_react_equiv_digest<F: Borrow<Func> + Sync>(
        &self,
        live: &BTreeSet<JsName>,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        ram_cache: Option<&PostOB1MemCache>,
        overrides: &BTreeMap<JsName, ReactFnDigestOverride>,
    ) -> Hash128 {
        let (universes_d, base_entries) =
            self.compute_base_react_equiv_entries(live, table, funcs, ram_cache);
        hash_react_equiv_entries_with_overrides(
            universes_d,
            &base_entries,
            table,
            funcs,
            ram_cache,
            overrides,
        )
    }
}

/// Finishes `program_react_equiv_digest` from a cached `(universes_digest, base_entries)` slice
/// plus any per-function `overrides`, producing output 100% bit-identical to
/// [`StageFnDigests::program_react_equiv_digest`].
pub(crate) fn hash_react_equiv_entries_with_overrides<F: Borrow<Func>>(
    universes_d: Hash128,
    base_entries: &[(JsName, Option<Hash128>)],
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    ram_cache: Option<&PostOB1MemCache>,
    overrides: &BTreeMap<JsName, ReactFnDigestOverride>,
) -> Hash128 {
    let mut ov_hashes: BTreeMap<&JsName, Hash128> = BTreeMap::new();
    if !overrides.is_empty() {
        let mut to_probe: Vec<(&JsName, Hash128, Hash128)> = Vec::new();
        for (name, ov) in overrides {
            if ov.has_erasable_react_str {
                to_probe.push((name, ov.exact, ov.tt_canon));
            } else {
                ov_hashes.insert(name, exact_as_react_equiv(ov.exact));
            }
        }
        if !to_probe.is_empty() {
            let mut misses: Vec<(&JsName, Hash128, Hash128)> = Vec::new();
            if let Some(cache) = ram_cache {
                let probe_keys: Vec<Hash128> = to_probe.iter().map(|&(_, ex, _)| ex).collect();
                let hits = cache.get_react_fn_equiv_batch(&probe_keys);
                for (entry, hit) in to_probe.into_iter().zip(hits) {
                    if let Some(eq_h) = hit {
                        ov_hashes.insert(entry.0, eq_h);
                    } else {
                        misses.push(entry);
                    }
                }
            } else {
                misses = to_probe;
            }
            if !misses.is_empty() {
                let mut to_cache: Vec<(Hash128, Hash128)> = Vec::new();
                for (name, ex, tt) in misses {
                    let eq = match (
                        table
                            .get(name)
                            .and_then(|it| it.jir.interns().map(|i| (it, i))),
                        funcs.get(name),
                    ) {
                        (Some((item, interns)), Some(Ok(f))) => {
                            compute_react_equiv_hash(name, item, f.borrow(), interns, tt)
                        }
                        _ => exact_as_react_equiv(ex),
                    };
                    ov_hashes.insert(name, eq);
                    if ram_cache.is_some() {
                        to_cache.push((ex, eq));
                    }
                }
                if let Some(cache) = ram_cache {
                    if !to_cache.is_empty() {
                        cache.insert_react_fn_equiv_batch(to_cache);
                    }
                }
            }
        }
    }

    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.program_react_equiv.v2\0");
    h.write(&universes_d.to_bytes());
    h.write(&(base_entries.len() as u64).to_le_bytes());
    for (name, base_opt) in base_entries {
        hash_str_lp(&mut h, name.as_str());
        let effective = ov_hashes.get(name).copied().or(*base_opt);
        match effective {
            Some(eq) => {
                h.write(&[1]);
                h.write(&eq.to_bytes());
            }
            None => h.write(&[0]),
        }
    }
    h.finish()
}

/// Lightweight per-function digest override recorded inside `opt::react_memo` when an earlier
/// sub-pass mutates a handful of functions in place, avoiding cloning `StageFnDigests`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReactFnDigestOverride {
    pub(crate) exact: Hash128,
    pub(crate) raw: Option<Hash128>,
    pub(crate) local_raw: Hash128,
    pub(crate) tt_canon: Hash128,
    pub(crate) has_erasable_react_str: bool,
}

/// Computes `(exact, Some(raw), local_raw, fn_types_digest, has_erasable_react_str)` for one
/// freshly mutated function, bit-identical to [`StageFnDigests::compute`].
pub(crate) fn compute_react_fn_override(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> ReactFnDigestOverride {
    let d = compute_fn_exact_and_raw_single(name, item, func, interns, true);
    ReactFnDigestOverride {
        exact: d.exact,
        raw: Some(d.raw.unwrap_or(d.exact)),
        local_raw: d.local_raw.unwrap_or(d.exact),
        tt_canon: d.fn_types,
        has_erasable_react_str: d.has_erasable_react_str,
    }
}

/// Fast local variant of [`compute_react_fn_override`] that skips hashing the entire CGU
/// `TypeTable` (`raw_ins`), computing `exact`, `local_raw`, `tt_canon`, and
/// `has_erasable_react_str` in O(|func|) for `unbox_scalar` / `scopes` / `callbacks`.
pub(crate) fn compute_react_fn_override_local(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
) -> ReactFnDigestOverride {
    let d = compute_fn_exact_and_raw_single_with_mode(
        name,
        item,
        func,
        interns,
        RawHashMode::LocalOnly,
    );
    ReactFnDigestOverride {
        exact: d.exact,
        raw: None,
        local_raw: d.local_raw.unwrap_or(d.exact),
        tt_canon: d.fn_types,
        has_erasable_react_str: d.has_erasable_react_str,
    }
}

// -------------------------------------------------------------------------------------------
// Public environment / plan hashing helpers for `misses.rs` and owned passes
// -------------------------------------------------------------------------------------------

#[inline]
pub(crate) fn combine_hash(tag: &[u8], a: Hash128, b: Hash128) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(tag);
    h.write(&a.to_bytes());
    h.write(&b.to_bytes());
    h.finish()
}

/// Computes a fast raw-ID digest of a single `Func` body (ignoring `Interns`, which do not change
/// during `field_effects.opt`), used to detect whether an optimization pass left the IR untouched
/// without cloning `Func`.
pub(crate) fn hash_func_ir_only_raw(func: &Func, interns: &Interns) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.func_ir_raw.v1\0");
    hash_func_body(&mut h, func, interns, true, true, None, None);
    h.finish()
}

/// Computes a fail-closed binding hash certifying that reusing a cached/synthesized `func` against
/// a live `(item, interns)` resolves every raw ID (`StrId`, `BytesId`, `SigId`, `SourceFactId`,
/// `OriginId`, `ItemId`), `item.jir.origins()`, and transitive `TypeId` closure identically —
/// without false-invalidating on unrelated CGU string churn.
pub(crate) fn compute_func_interns_binding_hash(
    name: &JsName,
    func: &Func,
    item: &LinkItem,
    interns: &Interns,
    input_exact: Hash128,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.func_interns_binding.v1\0");
    h.write(&exe_fingerprint().to_bytes());
    h.write(&input_exact.to_bytes());
    hash_item_metadata(&mut h, name, item);
    hash_item_origins_canonical(&mut h, item, interns);
    let mut roots =
        Vec::with_capacity(func.sig.arguments.len() + func.values.len() + func.cells.len() + 4);
    if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
        roots.push(ty);
    }
    let mut dummy_raw = Hasher128::new();
    let mut dual = DualBodyCtx {
        raw_extras: Some(&mut dummy_raw),
        root_tys: &mut roots,
        has_erasable_non_react: false,
        has_erasable_react_str: false,
        has_react_memo_marker: false,
    };
    hash_func_body(&mut h, func, interns, true, true, None, Some(&mut dual));
    let fn_types = compute_single_closure_digest(&roots, interns);
    h.write(&fn_types.to_bytes());
    h.finish()
}

/// Fail-closed validator for a cached `b1_promote_symbol_once` snapshot entry.
pub(crate) fn validate_promote_symbol_once_entry(
    entry: &CachedPromoteSymbolOnceResult,
    table: &BTreeMap<JsName, LinkItem>,
    digests: &StageFnDigests,
) -> bool {
    if entry.touched_input_local_raw_hashes.len() != entry.modified_funcs.len() {
        return false;
    }
    entry.modified_funcs.iter().all(|(name, (vf, ins_opt, _))| {
        let Some(&expected_local_raw) = entry.touched_input_local_raw_hashes.get(name) else {
            return false;
        };
        if digests.local_raw_of(name) != Some(expected_local_raw) {
            return false;
        }
        let Some(item) = table.get(name) else {
            return false;
        };
        if let Some(cached_arc) = ins_opt.as_ref() {
            if matches!(item.jir, LinkJir::Decoded { .. })
                && entry.touched_input_raw_hashes.get(name).copied() != digests.raw_of(name)
            {
                return false;
            }
            if let Some(origins) = item.jir.origins() {
                let Some(cur_ins) = item.jir.interns() else {
                    return false;
                };
                if ThinSummary::compute_origin_full_hash(Some(origins), cached_arc)
                    != ThinSummary::compute_origin_full_hash(Some(origins), cur_ins)
                {
                    return false;
                }
            }
            true
        } else {
            let (Some(cur_ins), Some(ex), Some(&expected_binding)) = (
                item.jir.interns(),
                digests.exact_of(name),
                entry.touched_output_binding_hashes.get(name),
            ) else {
                return false;
            };
            compute_func_interns_binding_hash(name, vf.as_func(), item, cur_ins, ex)
                == expected_binding
        }
    })
}

fn backing_object_interns_checksum(item: &LinkItem) -> Option<Hash128> {
    let obj = crate::link::partition::backing_object(&item.jir)?;
    super::object_section_checksum(obj, SectionId::Interns)
}

#[inline]
pub(crate) fn hash_str_lp(hasher: &mut Hasher128, s: &str) {
    let bytes = s.as_bytes();
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

#[inline]
fn hash_bytes_lp(hasher: &mut Hasher128, bytes: &[u8]) {
    hasher.write(&(bytes.len() as u64).to_le_bytes());
    hasher.write(bytes);
}

#[inline]
fn hash_opt_u32(hasher: &mut Hasher128, val: Option<u32>) {
    match val {
        Some(v) => {
            hasher.write(&[1]);
            hasher.write(&v.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
}

#[inline]
fn hash_def_id(hasher: &mut Hasher128, def: DefinitionId) {
    hasher.write(&def.crate_id.to_le_bytes());
    hasher.write(&def.local_hash.to_le_bytes());
}

#[inline]
fn hash_item_id(hasher: &mut Hasher128, id: ItemId) {
    hash_def_id(hasher, id.definition);
    hasher.write(&id.instantiation.to_le_bytes());
}

struct StdHasher128<'a>(&'a mut Hasher128);

impl std::hash::Hasher for StdHasher128<'_> {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0.write(bytes);
    }

    #[inline]
    fn finish(&self) -> u64 {
        0
    }
}

#[inline]
fn hash_std<T: std::hash::Hash>(hasher: &mut Hasher128, value: &T) {
    let mut adapter = StdHasher128(hasher);
    value.hash(&mut adapter);
}

pub(crate) fn hash_name_set(hasher: &mut Hasher128, set: &BTreeSet<JsName>) {
    hasher.write(&(set.len() as u64).to_le_bytes());
    for name in set {
        hash_str_lp(hasher, name.as_str());
    }
}

pub(crate) fn hash_type_set(hasher: &mut Hasher128, set: &BTreeSet<TypeId>) {
    hasher.write(&(set.len() as u64).to_le_bytes());
    for ty in set {
        hasher.write(&ty.0.to_le_bytes());
    }
}

pub(crate) fn hash_roots(hasher: &mut Hasher128, roots: &[String]) {
    hasher.write(&(roots.len() as u64).to_le_bytes());
    for root in roots {
        hash_str_lp(hasher, root);
    }
}

pub(crate) fn hash_carrier_policy(hasher: &mut Hasher128, policy: CarrierPolicy) {
    let bit = |c: Carrier| {
        match c {
            Carrier::Baseline
            | Carrier::FmtKernel
            | Carrier::NativeBox
            | Carrier::NativeMap
            | Carrier::NativeRc
            | Carrier::NativeVec
            | Carrier::SoaVec => {}
        }
        u8::from(policy.allows(c))
    };
    hasher.write(&[
        bit(Carrier::Baseline),
        bit(Carrier::FmtKernel),
        bit(Carrier::NativeBox),
        bit(Carrier::NativeMap),
        bit(Carrier::NativeRc),
        bit(Carrier::NativeVec),
        bit(Carrier::SoaVec),
    ]);
}

pub(crate) fn hash_repr_bodies(hasher: &mut Hasher128, bodies: &BTreeMap<JsName, NativeBody>) {
    hasher.write(&(bodies.len() as u64).to_le_bytes());
    for (name, body) in bodies {
        hash_str_lp(hasher, name.as_str());
        hasher.write(&(body.parameters.len() as u64).to_le_bytes());
        for p in &body.parameters {
            hash_str_lp(hasher, p);
        }
        hasher.write(&(body.statements.len() as u64).to_le_bytes());
        for stmt in &body.statements {
            hash_stmt_canonical(stmt, hasher);
        }
    }
}

pub(crate) fn hash_pod_flat_plan(hasher: &mut Hasher128, pod_flat: &PodFlatPlan) {
    let layouts = pod_flat.layouts();
    hasher.write(&(layouts.len() as u64).to_le_bytes());
    for (&ty, layout) in layouts {
        hasher.write(&ty.0.to_le_bytes());
        let elem_tag = match layout.elem {
            PodFlatElem::U8 => 0u8,
            PodFlatElem::I8 => 1,
        };
        hasher.write(&[elem_tag, layout.depth]);
        hasher.write(&layout.len.to_le_bytes());
        hasher.write(&(layout.fields.len() as u64).to_le_bytes());
        for f in &layout.fields {
            match *f {
                PodFlatFieldKind::Zst => hasher.write(&[0]),
                PodFlatFieldKind::ByteLeaf { offset } => {
                    hasher.write(&[1]);
                    hasher.write(&offset.to_le_bytes());
                }
                PodFlatFieldKind::SubBytes {
                    offset,
                    len,
                    ty: sub_ty,
                } => {
                    hasher.write(&[2]);
                    hasher.write(&offset.to_le_bytes());
                    hasher.write(&len.to_le_bytes());
                    hasher.write(&sub_ty.0.to_le_bytes());
                }
            }
        }
        hasher.write(&(layout.nested_pod_flat.len() as u64).to_le_bytes());
        for &nested in &layout.nested_pod_flat {
            hasher.write(&nested.0.to_le_bytes());
        }
    }
}

pub(crate) fn hash_flat_i64_plan(hasher: &mut Hasher128, plan: &FlatI64ArrayPlan) {
    let tys: Vec<TypeId> = plan.types().collect();
    hasher.write(&(tys.len() as u64).to_le_bytes());
    for ty in tys {
        hasher.write(&ty.0.to_le_bytes());
    }
}

pub(crate) fn hash_drop_glue_index(hasher: &mut Hasher128, dg: &DropGlueIndex) {
    hasher.write(&(dg.len() as u64).to_le_bytes());
    for (&ty, name) in dg {
        hasher.write(&ty.0.to_le_bytes());
        hash_str_lp(hasher, name);
    }
}

pub(crate) fn hash_type_field_set(hasher: &mut Hasher128, set: &BTreeSet<(TypeId, u32)>) {
    hasher.write(&(set.len() as u64).to_le_bytes());
    for &(ty, field) in set {
        hasher.write(&ty.0.to_le_bytes());
        hasher.write(&field.to_le_bytes());
    }
}

pub(crate) fn hash_vtable_index(hasher: &mut Hasher128, vtables: &VtableIndex) {
    hasher.write(&(vtables.len() as u64).to_le_bytes());
    for (&(ty, principal), name) in vtables {
        hasher.write(&ty.0.to_le_bytes());
        match principal {
            Some(key) => {
                hasher.write(&[1]);
                hash_def_id(hasher, key.def);
                hasher.write(&key.args_hash.to_le_bytes());
            }
            None => hasher.write(&[0]),
        }
        hash_str_lp(hasher, name);
    }
}

pub(crate) fn hash_item_index(hasher: &mut Hasher128, items: &ItemIndex) {
    hasher.write(&(items.len() as u64).to_le_bytes());
    for (&id, entry) in items {
        hash_item_id(hasher, id);
        hash_str_lp(hasher, &entry.name);
        match entry.params {
            Some(p) => {
                hasher.write(&[1]);
                hasher.write(&(p as u64).to_le_bytes());
            }
            None => hasher.write(&[0]),
        }
        match entry.result {
            Some(r) => {
                hasher.write(&[1]);
                hasher.write(&r.0.to_le_bytes());
            }
            None => hasher.write(&[0]),
        }
        hasher.write(&(entry.arguments.len() as u64).to_le_bytes());
        for &arg in &entry.arguments {
            hasher.write(&arg.0.to_le_bytes());
        }
        hasher.write(&[
            u8::from(entry.caller_location),
            u8::from(entry.is_core),
            u8::from(entry.is_zst_closure_receiver),
        ]);
        match entry.standard {
            Some(op) => {
                hasher.write(&[1]);
                hash_std(hasher, &op);
            }
            None => hasher.write(&[0]),
        }
    }
}

pub(crate) fn extract_linked_interns_arc(item: &LinkItem) -> Option<Arc<Interns>> {
    match &item.jir {
        LinkJir::Decoded { linked_interns, .. }
        | LinkJir::Encoded { linked_interns, .. }
        | LinkJir::EvictedFn { linked_interns, .. }
        | LinkJir::SummaryOnly { linked_interns, .. } => linked_interns.clone(),
        LinkJir::Synthesized => None,
    }
}

pub(crate) fn hash_item_metadata_pub(hasher: &mut Hasher128, name: &JsName, item: &LinkItem) {
    hash_item_metadata(hasher, name, item);
}

pub(crate) fn hash_fat_str_region(hasher: &mut Hasher128, region: &FatStrRegion) {
    match region {
        FatStrRegion::Disabled => hasher.write(&[0]),
        FatStrRegion::Active(active) => {
            hasher.write(&[1]);
            hash_name_set(hasher, &active.fat_only);
            hash_name_set(hasher, &active.shared_clones);
            hasher.write(&(active.entry_str_params.len() as u64).to_le_bytes());
            for (name, &idx) in &active.entry_str_params {
                hash_str_lp(hasher, name.as_str());
                hasher.write(&(idx as u64).to_le_bytes());
            }
            hasher.write(&(active.exit_str_params.len() as u64).to_le_bytes());
            for (name, &idx) in &active.exit_str_params {
                hash_str_lp(hasher, name.as_str());
                hasher.write(&(idx as u64).to_le_bytes());
            }
            hash_name_set(hasher, &active.fat_statics);
            hash_name_set(hasher, &active.fat_only_vtables);
            hash_name_set(hasher, &active.shared_vtables);
        }
    }
}

fn register_known_interns(
    known: &mut Vec<(Arc<Interns>, u32, Option<Hash128>)>,
    arc: Arc<Interns>,
    u_idx: u32,
    raw_ins: Option<Hash128>,
) {
    if let Some(entry) = known.iter_mut().find(|(a, _, _)| Arc::ptr_eq(a, &arc)) {
        if entry.2.is_none() && raw_ins.is_some() {
            entry.2 = raw_ins;
        }
        return;
    }
    known.push((arc, u_idx, raw_ins));
}

fn lookup_known_u_idx(
    known: &[(Arc<Interns>, u32, Option<Hash128>)],
    arc: &Arc<Interns>,
) -> Option<u32> {
    known
        .iter()
        .find(|(a, _, _)| Arc::ptr_eq(a, arc))
        .map(|&(_, u_idx, _)| u_idx)
}

fn lookup_known_raw_ins(
    known: &[(Arc<Interns>, u32, Option<Hash128>)],
    arc: &Arc<Interns>,
) -> Option<Hash128> {
    known
        .iter()
        .find(|(a, _, _)| Arc::ptr_eq(a, arc))
        .and_then(|&(_, _, raw)| raw)
}

// -------------------------------------------------------------------------------------------
// Transient per-stage `PrehashedInterns`, reachable type-closure hashing & union digests
// -------------------------------------------------------------------------------------------

/// Deterministic zero-cost hasher for pre-hashed [`TypeId`] (`u128`) keys in private per-stage
/// lookup maps (never iterated for observable ordering or digests).
#[derive(Clone, Copy, Default)]
struct BuildTypeIdHasher;

#[derive(Default)]
struct TypeIdHasher(u64);

impl Hasher for TypeIdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut acc = self.0;
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            acc ^= u64::from_le_bytes(buf);
        }
        self.0 = acc;
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 ^= (i as u64) ^ ((i >> 64) as u64);
    }
}

impl BuildHasher for BuildTypeIdHasher {
    type Hasher = TypeIdHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        TypeIdHasher(0)
    }
}

#[derive(Clone, Copy)]
enum ChildType {
    Slot(u32),
    Missing(TypeId),
}

struct PrehashedTypeNode {
    canon_hash: Hash128,
    children: Vec<ChildType>,
}

/// Reusable per-worker scratch buffers for [`PrehashedInterns::closure_digest`], avoiding
/// per-function bitset allocations across 2,700+ functions.
struct TypeWalkScratch {
    roots: Vec<TypeId>,
    visited_bits: Vec<u64>,
    dirty_words: Vec<usize>,
    visited_slots: Vec<u32>,
    missing_visited: Vec<TypeId>,
    queue: VecDeque<ChildType>,
}

impl TypeWalkScratch {
    fn new() -> Self {
        Self {
            roots: Vec::with_capacity(64),
            visited_bits: Vec::new(),
            dirty_words: Vec::with_capacity(32),
            visited_slots: Vec::with_capacity(64),
            missing_visited: Vec::new(),
            queue: VecDeque::with_capacity(64),
        }
    }
}

struct PrehashedInterns {
    universe: UniverseTypeTable,
    raw_ins: Hash128,
    type_slots: HashMap<TypeId, u32, BuildTypeIdHasher>,
    slot_tys: Vec<TypeId>,
    nodes: Vec<PrehashedTypeNode>,
}

#[inline]
fn hash_type_table_header(interns: &Interns) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.type_hdr.v1\0");
    match interns.types.sentinel_none() {
        Some(s) => {
            h.write(&[1]);
            hash_str_lp(&mut h, s);
        }
        None => h.write(&[0]),
    }
    match interns.types.err_box_ctor() {
        Some(s) => {
            h.write(&[1]);
            hash_str_lp(&mut h, s);
        }
        None => h.write(&[0]),
    }
    h.finish()
}

#[inline]
fn hash_type_table_entries(
    header_hash: Hash128,
    len: usize,
    entries: impl IntoIterator<Item = (TypeId, Hash128)>,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.tt_union_entries.v1\0");
    h.write(&header_hash.to_bytes());
    h.write(&(len as u64).to_le_bytes());
    for (ty, dh) in entries {
        h.write(&ty.0.to_le_bytes());
        h.write(&dh.to_bytes());
    }
    h.finish()
}

#[inline]
fn hash_missing_type_node(ty: TypeId, interns: &Interns) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.type_missing.v1\0");
    h.write(&ty.0.to_le_bytes());
    match interns.types.specialized_enum_repr(ty) {
        Some(spec) => {
            h.write(&[1]);
            hash_specialized_enum_repr(&mut h, spec);
        }
        None => h.write(&[0]),
    }
    h.finish()
}

fn hash_type_descriptor_node(
    desc: &TypeDescriptor,
    interns: &Interns,
    need_raw: bool,
    out_children: &mut Vec<TypeId>,
) -> (Hash128, Hash128) {
    let mut canon = Hasher128::new();
    let mut raw = Hasher128::new();
    canon.write(b"mires.post_o_cache.type_node.v1\0");
    hash_type_descriptor(
        &mut canon,
        need_raw.then_some(&mut raw),
        desc,
        interns,
        Some(out_children),
    );
    match interns.types.specialized_enum_repr(desc.id) {
        Some(spec) => {
            canon.write(&[1]);
            hash_specialized_enum_repr(&mut canon, spec);
        }
        None => canon.write(&[0]),
    }
    out_children.sort_unstable();
    out_children.dedup();
    (
        canon.finish(),
        if need_raw {
            raw.finish()
        } else {
            Hash128::default()
        },
    )
}

fn finish_interns_raw_digest(
    interns: &Interns,
    full_canon: Hash128,
    type_raw_hashes: impl IntoIterator<Item = Hash128>,
) -> Hash128 {
    let mut raw = Hasher128::new();
    raw.write(b"mires.post_o_cache.interns_raw.v2\0");
    raw.write(&full_canon.to_bytes());
    for rh in type_raw_hashes {
        raw.write(&rh.to_bytes());
    }
    raw.write(&(interns.strings.len() as u64).to_le_bytes());
    for s in interns.strings.iter() {
        hash_str_lp(&mut raw, s);
    }
    raw.write(&(interns.bytes.len() as u64).to_le_bytes());
    for b in interns.bytes.iter() {
        hash_bytes_lp(&mut raw, b);
    }
    raw.write(&(interns.sigs.len() as u64).to_le_bytes());
    for sig in interns.sigs.descriptors.iter() {
        hasher_sig_fields(&mut raw, sig, interns, true, None);
    }
    raw.write(&(interns.source_facts.len() as u64).to_le_bytes());
    for sf in interns.source_facts.iter() {
        raw.write(&sf.file.0.to_le_bytes());
        raw.write(&sf.line.to_le_bytes());
        raw.write(&sf.col.to_le_bytes());
    }
    raw.finish()
}

fn build_universe_only(interns: &Interns, allow_inner_par: bool) -> UniverseTypeTable {
    let header_hash = hash_type_table_header(interns);
    let mut descs: Vec<&TypeDescriptor> = interns.types.iter().collect();
    descs.sort_by_key(|d| d.id);
    let num_types = descs.len();
    let hash_chunk = |chunk: &[&TypeDescriptor]| -> Vec<(TypeId, Hash128)> {
        let mut out = Vec::with_capacity(chunk.len());
        let mut dummy_children = Vec::new();
        for &desc in chunk {
            dummy_children.clear();
            let (canon_hash, _) =
                hash_type_descriptor_node(desc, interns, false, &mut dummy_children);
            out.push((desc.id, canon_hash));
        }
        out
    };
    let entries_vec: Vec<(TypeId, Hash128)> =
        if allow_inner_par && num_types > 512 && crate::par::num_threads() > 1 {
            let chunk_size = (num_types / (crate::par::num_threads() * 4)).clamp(64, 256);
            let chunks: Vec<&[&TypeDescriptor]> = descs.chunks(chunk_size).collect();
            crate::par::map(&chunks, |c| hash_chunk(c))
                .into_iter()
                .flatten()
                .collect()
        } else {
            hash_chunk(&descs)
        };
    let full_canon =
        hash_type_table_entries(header_hash, entries_vec.len(), entries_vec.iter().copied());
    UniverseTypeTable {
        header_hash,
        entries: Arc::from(entries_vec),
        full_canon,
    }
}

fn build_universe_and_raw_only(interns: &Interns) -> (UniverseTypeTable, Hash128) {
    let header_hash = hash_type_table_header(interns);
    let mut descs: Vec<&TypeDescriptor> = interns.types.iter().collect();
    descs.sort_by_key(|d| d.id);
    let mut entries_vec: Vec<(TypeId, Hash128)> = Vec::with_capacity(descs.len());
    let mut raw_hashes: Vec<Hash128> = Vec::with_capacity(descs.len());
    let mut dummy_children: Vec<TypeId> = Vec::new();
    for desc in descs {
        dummy_children.clear();
        let (ch, rh) = hash_type_descriptor_node(desc, interns, true, &mut dummy_children);
        entries_vec.push((desc.id, ch));
        raw_hashes.push(rh);
    }
    let full_canon =
        hash_type_table_entries(header_hash, entries_vec.len(), entries_vec.iter().copied());
    let raw_ins = finish_interns_raw_digest(interns, full_canon, raw_hashes);
    (
        UniverseTypeTable {
            header_hash,
            entries: Arc::from(entries_vec),
            full_canon,
        },
        raw_ins,
    )
}

fn hash_interns_raw_only(interns: &Interns) -> Hash128 {
    build_universe_and_raw_only(interns).1
}

impl PrehashedInterns {
    fn build(interns: &Interns, need_raw: bool, allow_inner_par: bool) -> Self {
        let header_hash = hash_type_table_header(interns);
        let mut descs: Vec<&TypeDescriptor> = interns.types.iter().collect();
        descs.sort_by_key(|d| d.id);

        let num_types = descs.len();
        let mut type_slots = HashMap::with_capacity_and_hasher(num_types, BuildTypeIdHasher);
        let mut slot_tys = Vec::with_capacity(num_types);
        for (idx, desc) in descs.iter().enumerate() {
            type_slots.insert(desc.id, idx as u32);
            slot_tys.push(desc.id);
        }

        let build_chunk = |chunk: &[&TypeDescriptor]| -> Vec<(PrehashedTypeNode, Hash128)> {
            let mut out = Vec::with_capacity(chunk.len());
            let mut raw_children = Vec::with_capacity(16);
            for &desc in chunk {
                raw_children.clear();
                let (canon_hash, raw_hash) =
                    hash_type_descriptor_node(desc, interns, need_raw, &mut raw_children);
                let children = raw_children
                    .iter()
                    .map(|&cty| match type_slots.get(&cty) {
                        Some(&slot) => ChildType::Slot(slot),
                        None => ChildType::Missing(cty),
                    })
                    .collect();
                out.push((
                    PrehashedTypeNode {
                        canon_hash,
                        children,
                    },
                    raw_hash,
                ));
            }
            out
        };

        let built_nodes: Vec<(PrehashedTypeNode, Hash128)> =
            if allow_inner_par && num_types > 512 && crate::par::num_threads() > 1 {
                let chunk_size = (num_types / (crate::par::num_threads() * 4)).clamp(64, 256);
                let chunks: Vec<&[&TypeDescriptor]> = descs.chunks(chunk_size).collect();
                crate::par::map(&chunks, |c| build_chunk(c))
                    .into_iter()
                    .flatten()
                    .collect()
            } else {
                build_chunk(&descs)
            };

        let mut nodes = Vec::with_capacity(num_types);
        let mut entries_vec: Vec<(TypeId, Hash128)> = Vec::with_capacity(num_types);
        let mut raw_hashes: Vec<Hash128> = if need_raw {
            Vec::with_capacity(num_types)
        } else {
            Vec::new()
        };
        for (&ty, (node, raw_h)) in slot_tys.iter().zip(built_nodes) {
            entries_vec.push((ty, node.canon_hash));
            if need_raw {
                raw_hashes.push(raw_h);
            }
            nodes.push(node);
        }
        let full_canon =
            hash_type_table_entries(header_hash, entries_vec.len(), entries_vec.iter().copied());
        let raw_ins = if need_raw {
            finish_interns_raw_digest(interns, full_canon, raw_hashes)
        } else {
            Hash128::default()
        };
        let universe = UniverseTypeTable {
            header_hash,
            entries: Arc::from(entries_vec),
            full_canon,
        };
        Self {
            universe,
            raw_ins,
            type_slots,
            slot_tys,
            nodes,
        }
    }

    fn closure_digest(
        &self,
        roots: &[TypeId],
        interns: &Interns,
        scratch: &mut TypeWalkScratch,
    ) -> Hash128 {
        let needed_words = self.nodes.len().div_ceil(64);
        if scratch.visited_bits.len() < needed_words {
            scratch.visited_bits.resize(needed_words, 0);
        }
        scratch.dirty_words.clear();
        scratch.visited_slots.clear();
        scratch.missing_visited.clear();
        scratch.queue.clear();

        for &root in roots {
            if let Some(&slot) = self.type_slots.get(&root) {
                let word = (slot as usize) >> 6;
                let mask = 1u64 << (slot & 63);
                let prev = scratch.visited_bits[word];
                if (prev & mask) == 0 {
                    if prev == 0 {
                        scratch.dirty_words.push(word);
                    }
                    scratch.visited_bits[word] = prev | mask;
                    scratch.visited_slots.push(slot);
                    scratch.queue.push_back(ChildType::Slot(slot));
                }
            } else if !scratch.missing_visited.contains(&root) {
                scratch.missing_visited.push(root);
            }
        }

        while let Some(item) = scratch.queue.pop_front() {
            if let ChildType::Slot(slot) = item {
                for &child in &self.nodes[slot as usize].children {
                    match child {
                        ChildType::Slot(cslot) => {
                            let word = (cslot as usize) >> 6;
                            let mask = 1u64 << (cslot & 63);
                            let prev = scratch.visited_bits[word];
                            if (prev & mask) == 0 {
                                if prev == 0 {
                                    scratch.dirty_words.push(word);
                                }
                                scratch.visited_bits[word] = prev | mask;
                                scratch.visited_slots.push(cslot);
                                scratch.queue.push_back(ChildType::Slot(cslot));
                            }
                        }
                        ChildType::Missing(cty) => {
                            if !scratch.missing_visited.contains(&cty) {
                                scratch.missing_visited.push(cty);
                            }
                        }
                    }
                }
            }
        }

        for &word in &scratch.dirty_words {
            scratch.visited_bits[word] = 0;
        }
        scratch.dirty_words.clear();

        // `slot_tys` is sorted ascending by `TypeId`, so sorting slot indices orders present
        // entries canonically by `TypeId` ascending (independent of traversal/root order).
        scratch.visited_slots.sort_unstable();
        scratch.missing_visited.sort_unstable();

        let mut h = Hasher128::new();
        h.write(b"mires.post_o_cache.type_closure.v1\0");
        h.write(&self.universe.header_hash.to_bytes());
        h.write(&(scratch.visited_slots.len() as u64).to_le_bytes());
        for &slot in &scratch.visited_slots {
            let idx = slot as usize;
            h.write(&self.slot_tys[idx].0.to_le_bytes());
            h.write(&self.nodes[idx].canon_hash.to_bytes());
        }
        h.write(&(scratch.missing_visited.len() as u64).to_le_bytes());
        for &mty in &scratch.missing_visited {
            h.write(&mty.0.to_le_bytes());
            h.write(&hash_missing_type_node(mty, interns).to_bytes());
        }
        h.finish()
    }
}

/// Computes the exact same reachable type-closure canonical digest as
/// [`PrehashedInterns::closure_digest`] for a single function without pre-hashing the whole
/// `TypeTable`.
fn compute_single_closure_digest(roots: &[TypeId], interns: &Interns) -> Hash128 {
    let header_hash = hash_type_table_header(interns);
    if roots.is_empty() {
        let mut h = Hasher128::new();
        h.write(b"mires.post_o_cache.type_closure.v1\0");
        h.write(&header_hash.to_bytes());
        h.write(&0u64.to_le_bytes());
        h.write(&0u64.to_le_bytes());
        return h.finish();
    }
    let mut present: BTreeMap<TypeId, Hash128> = BTreeMap::new();
    let mut missing: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack: Vec<TypeId> = roots.to_vec();
    let mut children: Vec<TypeId> = Vec::with_capacity(16);

    while let Some(ty) = stack.pop() {
        if present.contains_key(&ty) || missing.contains(&ty) {
            continue;
        }
        if let Some(desc) = interns.types.get(ty) {
            children.clear();
            let (canon_hash, _) = hash_type_descriptor_node(desc, interns, false, &mut children);
            present.insert(ty, canon_hash);
            for &c in &children {
                if !present.contains_key(&c) && !missing.contains(&c) {
                    stack.push(c);
                }
            }
        } else {
            missing.insert(ty);
        }
    }

    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.type_closure.v1\0");
    h.write(&header_hash.to_bytes());
    h.write(&(present.len() as u64).to_le_bytes());
    for (ty, canon_hash) in present {
        h.write(&ty.0.to_le_bytes());
        h.write(&canon_hash.to_bytes());
    }
    h.write(&(missing.len() as u64).to_le_bytes());
    for mty in missing {
        h.write(&mty.0.to_le_bytes());
        h.write(&hash_missing_type_node(mty, interns).to_bytes());
    }
    h.finish()
}

fn compute_unique_prehashed_interns<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    scope: Option<&BTreeSet<JsName>>,
    need_raw: bool,
) -> BTreeMap<InternsKey<'a>, PrehashedInterns> {
    let mut unique: BTreeMap<InternsKey<'a>, &'a Interns> = BTreeMap::new();
    if let Some(live) = scope {
        for name in live {
            if let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) {
                unique.entry(InternsKey::of(interns)).or_insert(interns);
            }
        }
    } else {
        for item in table.values() {
            if let Some(interns) = item.jir.interns() {
                unique.entry(InternsKey::of(interns)).or_insert(interns);
            }
        }
    }
    let pairs: Vec<(InternsKey<'a>, &'a Interns)> = unique.into_iter().collect();
    let built = if pairs.len() > 1 && crate::par::num_threads() > 1 {
        crate::par::map_owned(pairs, |(k, ins)| {
            (k, PrehashedInterns::build(ins, need_raw, false))
        })
    } else {
        pairs
            .into_iter()
            .map(|(k, ins)| (k, PrehashedInterns::build(ins, need_raw, true)))
            .collect()
    };
    built.into_iter().collect()
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum SubsetCheck {
    ConsistentSubset,
    HasExtra,
    Conflict,
}

/// Zero-allocation O(|sub| + |sup|) sorted-slice check testing whether every `(TypeId, Hash128)`
/// in `sub` is present in `sup` with an identical canonical descriptor hash.
fn check_sorted_subset(sub: &[(TypeId, Hash128)], sup: &[(TypeId, Hash128)]) -> SubsetCheck {
    let (mut i, mut j) = (0usize, 0usize);
    let mut has_extra = false;
    while i < sub.len() {
        let (sub_ty, sub_h) = sub[i];
        while j < sup.len() && sup[j].0 < sub_ty {
            j += 1;
        }
        if j < sup.len() && sup[j].0 == sub_ty {
            if sup[j].1 != sub_h {
                return SubsetCheck::Conflict;
            }
            i += 1;
            j += 1;
        } else {
            has_extra = true;
            i += 1;
        }
    }
    if has_extra {
        SubsetCheck::HasExtra
    } else {
        SubsetCheck::ConsistentSubset
    }
}

/// Computes a deterministic deduplicated-union `TypeTable` digest over universes sharing `hdr`,
/// preserving subset/merge invariance even when two CGUs hold distinct descriptors for the same
/// `TypeId` (by hashing the sorted unique set of descriptor hashes per `TypeId`).
fn compute_same_header_union_digest(
    universes: &[&UniverseTypeTable],
    hdr: Hash128,
) -> (Hash128, bool) {
    debug_assert!(!universes.is_empty());
    if universes.len() == 1 {
        return (universes[0].full_canon, false);
    }

    // Fast path: find the largest universe and test whether every other universe is a consistent
    // subset (covers `Interns_B ⊆ Interns_A` on `phase_o_partial_hit` and identical universes in
    // O(N) with zero allocations).
    let (max_pos, max_u) = universes
        .iter()
        .enumerate()
        .max_by_key(|&(_, u)| u.entries.len())
        .expect("universes is non-empty");
    let mut all_subset = true;
    let mut conflict = false;
    for (pos, u) in universes.iter().enumerate() {
        if pos == max_pos || u.full_canon == max_u.full_canon {
            continue;
        }
        match check_sorted_subset(&u.entries, &max_u.entries) {
            SubsetCheck::ConsistentSubset => {}
            SubsetCheck::HasExtra => all_subset = false,
            SubsetCheck::Conflict => {
                conflict = true;
                break;
            }
        }
    }
    if !conflict && all_subset {
        return (max_u.full_canon, false);
    }

    // General path: collect all `(TypeId, canonical_desc_hash)` pairs, deduplicate, and hash
    // either conflict-free (bit-identical to a single merged universe's `full_canon`) or per-TypeId
    // sorted conflict set (still 100% invariant to adding/removing subset universes and 100%
    // fail-closed on any added, removed, or mutated descriptor).
    let mut seen_canons: Vec<Hash128> = Vec::with_capacity(universes.len());
    let mut total_entries = 0usize;
    let mut unique_u: Vec<&UniverseTypeTable> = Vec::with_capacity(universes.len());
    for &u in universes {
        if !seen_canons.contains(&u.full_canon) {
            seen_canons.push(u.full_canon);
            total_entries = total_entries.saturating_add(u.entries.len());
            unique_u.push(u);
        }
    }
    if unique_u.len() == 1 {
        return (unique_u[0].full_canon, false);
    }
    let mut pairs: Vec<(TypeId, Hash128)> = Vec::with_capacity(total_entries);
    for u in unique_u {
        pairs.extend_from_slice(&u.entries);
    }
    pairs.sort_unstable();
    pairs.dedup();

    let has_conflict = pairs.windows(2).any(|w| w[0].0 == w[1].0);
    if !has_conflict {
        return (hash_type_table_entries(hdr, pairs.len(), pairs), false);
    }

    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.tt_union_conflict.v1\0");
    h.write(&hdr.to_bytes());
    let mut distinct_tys = 0u64;
    let mut i = 0usize;
    while i < pairs.len() {
        let ty = pairs[i].0;
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == ty {
            j += 1;
        }
        distinct_tys += 1;
        h.write(&ty.0.to_le_bytes());
        h.write(&((j - i) as u64).to_le_bytes());
        for &(_, dh) in &pairs[i..j] {
            h.write(&dh.to_bytes());
        }
        i = j;
    }
    h.write(&distinct_tys.to_le_bytes());
    (h.finish(), true)
}

/// Computes a deterministic deduplicated-union `TypeTable` digest across `universes`.
///
/// Groups universes by `(sentinel_none, err_box_ctor)` `header_hash` so disjoint header
/// namespaces (e.g. raw unspecialized `obj.interns()` vs `enum_repr`-specialized `Arc<Interns>`)
/// each independently preserve subset/merge invariance (`Interns_B ⊆ Interns_A` on
/// `phase_o_partial_hit`), while failing closed on any added, removed, or mutated header or
/// `(TypeId, canonical_descriptor)` entry.
fn compute_union_universes_digest(universes: &[&UniverseTypeTable]) -> Hash128 {
    let mut out = Hasher128::new();
    out.write(b"mires.post_o_cache.union_tt.v2\0");
    if universes.is_empty() {
        out.write(&[0]);
        return out.finish();
    }
    if universes.len() == 1 {
        out.write(&[1]);
        out.write(&universes[0].full_canon.to_bytes());
        return out.finish();
    }

    let first_hdr = universes[0].header_hash;
    let same_hdr = universes[1..].iter().all(|u| u.header_hash == first_hdr);
    if same_hdr {
        let (group_h, has_conflict) = compute_same_header_union_digest(universes, first_hdr);
        out.write(&[if has_conflict { 2 } else { 1 }]);
        out.write(&group_h.to_bytes());
        return out.finish();
    }

    let mut by_hdr: BTreeMap<Hash128, Vec<&UniverseTypeTable>> = BTreeMap::new();
    for &u in universes {
        by_hdr.entry(u.header_hash).or_default().push(u);
    }
    out.write(&[3]);
    out.write(&(by_hdr.len() as u64).to_le_bytes());
    for (hdr, group) in by_hdr {
        let (group_h, has_conflict) = compute_same_header_union_digest(&group, hdr);
        out.write(&hdr.to_bytes());
        out.write(&[u8::from(has_conflict)]);
        out.write(&group_h.to_bytes());
    }
    out.finish()
}

#[cfg(test)]
fn hash_single_interns(interns: &Interns, need_raw: bool) -> (Hash128, Hash128) {
    let pre = PrehashedInterns::build(interns, need_raw, false);
    (pre.universe.full_canon, pre.raw_ins)
}

fn hash_str_id(hasher: &mut Hasher128, id: StrId, interns: &Interns, include_raw: bool) {
    if include_raw {
        hasher.write(&id.0.to_le_bytes());
    }
    match interns.str(id) {
        Some(s) => {
            hasher.write(&[1]);
            hash_str_lp(hasher, s);
        }
        None => {
            hasher.write(&[0]);
            hasher.write(&id.0.to_le_bytes());
        }
    }
}

fn hash_bytes_id(hasher: &mut Hasher128, id: BytesId, interns: &Interns, include_raw: bool) {
    if include_raw {
        hasher.write(&id.0.to_le_bytes());
    }
    match interns.bytes(id) {
        Some(b) => {
            hasher.write(&[1]);
            hash_bytes_lp(hasher, b);
        }
        None => {
            hasher.write(&[0]);
            hasher.write(&id.0.to_le_bytes());
        }
    }
}

fn hash_source_fact_id(
    hasher: &mut Hasher128,
    id: SourceFactId,
    interns: &Interns,
    include_raw: bool,
) {
    if include_raw {
        hasher.write(&id.0.to_le_bytes());
    }
    match interns.source_fact(id) {
        Some(sf) => {
            hasher.write(&[1]);
            hash_str_id(hasher, sf.file, interns, include_raw);
            hasher.write(&sf.line.to_le_bytes());
            hasher.write(&sf.col.to_le_bytes());
        }
        None => {
            hasher.write(&[0]);
            hasher.write(&id.0.to_le_bytes());
        }
    }
}

fn hasher_sig_fields(
    hasher: &mut Hasher128,
    sig: &SigDescriptor,
    interns: &Interns,
    include_raw: bool,
    mut out_children: Option<&mut Vec<TypeId>>,
) {
    hasher.write(&(sig.inputs.len() as u64).to_le_bytes());
    for &ty in &sig.inputs {
        hasher.write(&ty.0.to_le_bytes());
        if let Some(ch) = out_children.as_deref_mut() {
            ch.push(ty);
        }
    }
    hasher.write(&sig.output.0.to_le_bytes());
    if let Some(ch) = out_children {
        ch.push(sig.output);
    }
    match sig.abi {
        SigAbi::Rust => hasher.write(&[0]),
        SigAbi::RustCall { spread_arity } => {
            hasher.write(&[1]);
            match spread_arity {
                Some(a) => {
                    hasher.write(&[1]);
                    hasher.write(&a.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
        }
        SigAbi::C => hasher.write(&[2]),
        SigAbi::Other(s) => {
            hasher.write(&[3]);
            hash_str_id(hasher, s, interns, include_raw);
        }
    }
    hasher.write(&[u8::from(sig.track_caller), u8::from(sig.unwind)]);
}

fn hash_sig_id(
    hasher: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    sig_id: SigId,
    interns: &Interns,
    out_children: Option<&mut Vec<TypeId>>,
) {
    if let Some(r) = raw.as_deref_mut() {
        r.write(&sig_id.0.to_le_bytes());
    }
    match interns.sigs.get(sig_id) {
        Some(sig) => {
            hasher.write(&[1]);
            if let Some(r) = raw {
                if let SigAbi::Other(s) = sig.abi {
                    r.write(&s.0.to_le_bytes());
                }
            }
            hasher_sig_fields(hasher, sig, interns, false, out_children);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_int_width(hasher: &mut Hasher128, width: IntWidth) {
    let tag = match width {
        IntWidth::W8 => 0u8,
        IntWidth::W16 => 1,
        IntWidth::W32 => 2,
        IntWidth::W64 => 3,
        IntWidth::W128 => 4,
    };
    hasher.write(&[tag]);
}

fn hash_pointer_form(hasher: &mut Hasher128, form: PointerForm) {
    let tag = match form {
        PointerForm::Thin => 0u8,
        PointerForm::Slot => 1,
        PointerForm::FatSlice => 2,
        PointerForm::FatDyn => 3,
        PointerForm::FatTail => 4,
        PointerForm::Str => 5,
    };
    hasher.write(&[tag]);
}

fn hash_wire_enum_repr(hasher: &mut Hasher128, repr: WireEnumRepr) {
    match repr {
        WireEnumRepr::Number { width, signed } => {
            hasher.write(&[0, u8::from(signed)]);
            hash_int_width(hasher, width);
        }
        WireEnumRepr::Tag { fieldless } => hasher.write(&[1, u8::from(fieldless)]),
        WireEnumRepr::State => hasher.write(&[2]),
    }
}

fn hash_specialized_enum_repr(hasher: &mut Hasher128, spec: SpecializedEnumRepr) {
    match spec {
        SpecializedEnumRepr::NullNiche {
            none_variant,
            some_variant,
        } => {
            hasher.write(&[1]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::IntTag { fieldless } => {
            hasher.write(&[2, u8::from(fieldless)]);
        }
        SpecializedEnumRepr::SentinelNiche {
            none_variant,
            some_variant,
            some_field,
        } => {
            hasher.write(&[3]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
            hasher.write(&some_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::ErrBox {
            ok_variant,
            ok_field,
            err_variant,
            err_field,
        } => {
            hasher.write(&[4]);
            hasher.write(&ok_variant.as_u32().to_le_bytes());
            hasher.write(&ok_field.as_u32().to_le_bytes());
            hasher.write(&err_variant.as_u32().to_le_bytes());
            hasher.write(&err_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::TypeofUnion(tu) => {
            hasher.write(&[5, tu.len() as u8]);
            for tv in tu.variants() {
                hasher.write(&[tv.tag.to_u8()]);
                hasher.write(&tv.raw_field().to_le_bytes());
            }
        }
        SpecializedEnumRepr::ZeroNicheU32 {
            none_variant,
            some_variant,
            some_field,
        } => {
            hasher.write(&[6]);
            hasher.write(&none_variant.as_u32().to_le_bytes());
            hasher.write(&some_variant.as_u32().to_le_bytes());
            hasher.write(&some_field.as_u32().to_le_bytes());
        }
        SpecializedEnumRepr::TaggedInt(ti) => {
            hasher.write(&[7, ti.len() as u8, u8::from(ti.is_wide32())]);
            for tv in ti.variants() {
                hasher.write(&[tv.kind.to_u8()]);
                hasher.write(&tv.raw_field().to_le_bytes());
            }
        }
    }
}

fn hash_field_descriptors(
    hasher: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    fields: &[FieldDescriptor],
    interns: &Interns,
    mut out_children: Option<&mut Vec<TypeId>>,
) {
    hasher.write(&(fields.len() as u64).to_le_bytes());
    for field in fields {
        match field.key {
            FieldKey::Name(s) => {
                hasher.write(&[0]);
                if let Some(r) = raw.as_deref_mut() {
                    r.write(&s.0.to_le_bytes());
                }
                hash_str_id(hasher, s, interns, false);
            }
            FieldKey::Index(i) => {
                hasher.write(&[1]);
                hasher.write(&i.to_le_bytes());
            }
            FieldKey::Transparent => hasher.write(&[2]),
        }
        hasher.write(&field.ty.0.to_le_bytes());
        if let Some(ch) = out_children.as_deref_mut() {
            ch.push(field.ty);
        }
        hasher.write(&field.offset.to_le_bytes());
    }
}

fn hash_type_descriptor(
    hasher: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    desc: &TypeDescriptor,
    interns: &Interns,
    mut out_children: Option<&mut Vec<TypeId>>,
) {
    let TypeDescriptor {
        id,
        name,
        kind,
        layout,
        js,
    } = desc;
    hasher.write(&id.0.to_le_bytes());
    match *name {
        Some(s) => {
            hasher.write(&[1]);
            if let Some(r) = raw.as_deref_mut() {
                r.write(&s.0.to_le_bytes());
            }
            hash_str_id(hasher, s, interns, false);
        }
        None => hasher.write(&[0]),
    }
    hash_type_kind(
        hasher,
        raw.as_deref_mut(),
        kind,
        interns,
        out_children.as_deref_mut(),
    );
    hash_layout_facts(hasher, layout);
    hash_js_facts(hasher, raw, js, interns, out_children);
}

fn hash_layout_facts(hasher: &mut Hasher128, layout: &LayoutFacts) {
    let LayoutFacts { shape, drop } = *layout;
    match shape {
        LayoutShape::Sized { size, align } => {
            hasher.write(&[0]);
            hasher.write(&size.to_le_bytes());
            hasher.write(&align.get().to_le_bytes());
        }
        LayoutShape::Unsized { prefix_size, align } => {
            hasher.write(&[1]);
            hasher.write(&prefix_size.to_le_bytes());
            hasher.write(&align.get().to_le_bytes());
        }
        LayoutShape::Unknown { sized } => hasher.write(&[2, u8::from(sized)]),
    }
    let drop_tag = match drop {
        DropKind::None => 0u8,
        DropKind::Structural => 1,
        DropKind::Own => 2,
    };
    hasher.write(&[drop_tag]);
}

fn hash_js_facts(
    hasher: &mut Hasher128,
    raw: Option<&mut Hasher128>,
    js: &JsFacts,
    interns: &Interns,
    mut out_children: Option<&mut Vec<TypeId>>,
) {
    let JsFacts {
        is_indirect,
        needs_clone,
        crosses_transparent_union,
        transparent,
        peeled,
        byte_element,
        shape,
        is_freeze,
    } = js;
    hasher.write(&[
        u8::from(*is_indirect),
        u8::from(*needs_clone),
        u8::from(*crosses_transparent_union),
        u8::from(*byte_element),
        u8::from(*is_freeze),
    ]);
    match transparent {
        Some(tf) => {
            hasher.write(&[1]);
            hasher.write(&tf.field.as_u32().to_le_bytes());
            hasher.write(&tf.ty.0.to_le_bytes());
            if let Some(ch) = out_children.as_deref_mut() {
                ch.push(tf.ty);
            }
        }
        None => hasher.write(&[0]),
    }
    hasher.write(&peeled.0.to_le_bytes());
    if let Some(ch) = out_children.as_deref_mut() {
        ch.push(*peeled);
    }
    match shape {
        JsShape::Plain => hasher.write(&[0]),
        JsShape::Int(int) => {
            hasher.write(&[1, u8::from(int.signed)]);
            hash_int_width(hasher, int.width);
        }
        JsShape::Pointer(form) => {
            hasher.write(&[2]);
            hash_pointer_form(hasher, *form);
        }
        JsShape::Enum(repr) => {
            hasher.write(&[3]);
            hash_wire_enum_repr(hasher, *repr);
        }
        JsShape::UnsizedTail(tf) => {
            hasher.write(&[4]);
            hasher.write(&tf.field.as_u32().to_le_bytes());
            hasher.write(&tf.ty.0.to_le_bytes());
            if let Some(ch) = out_children {
                ch.push(tf.ty);
            }
        }
        JsShape::PositionalFields(fields) => {
            hasher.write(&[5]);
            hash_field_descriptors(hasher, raw, fields.as_slice(), interns, out_children);
        }
        JsShape::Coroutine { upvar_fields } => {
            hasher.write(&[6]);
            hash_field_descriptors(hasher, raw, upvar_fields.as_slice(), interns, out_children);
        }
    }
}

fn hash_struct_meta(hasher: &mut Hasher128, meta: &StructMeta) {
    let StructMeta {
        candidate,
        iterator,
        boundary_kind,
        well_known,
    } = *meta;
    let hash_alloc = |h: &mut Hasher128, a: HeapAllocator| match a {
        HeapAllocator::Global => h.write(&[0]),
        HeapAllocator::Custom => h.write(&[1]),
        HeapAllocator::Unknown => h.write(&[2]),
    };
    match candidate {
        StructCandidate::None => hasher.write(&[0]),
        StructCandidate::Box(a) => {
            hasher.write(&[1]);
            hash_alloc(hasher, a);
        }
        StructCandidate::Vec(a) => {
            hasher.write(&[2]);
            hash_alloc(hasher, a);
        }
        StructCandidate::String => hasher.write(&[3]),
        StructCandidate::BTreeMap(a) => {
            hasher.write(&[4]);
            hash_alloc(hasher, a);
        }
        StructCandidate::Rc(a) => {
            hasher.write(&[5]);
            hash_alloc(hasher, a);
        }
        StructCandidate::Arc(a) => {
            hasher.write(&[6]);
            hash_alloc(hasher, a);
        }
        StructCandidate::RefCell => hasher.write(&[7]),
        StructCandidate::RefCellRef => hasher.write(&[8]),
        StructCandidate::RefCellRefMut => hasher.write(&[9]),
        StructCandidate::Mutex => hasher.write(&[10]),
        StructCandidate::MutexGuard => hasher.write(&[11]),
        StructCandidate::RwLock => hasher.write(&[12]),
        StructCandidate::RwLockReadGuard => hasher.write(&[13]),
        StructCandidate::RwLockWriteGuard => hasher.write(&[14]),
    }
    let it_tag = match iterator {
        IteratorIdentity::None => 0u8,
        IteratorIdentity::Slice => 1,
        IteratorIdentity::Enumerate => 2,
        IteratorIdentity::Take => 3,
        IteratorIdentity::Skip => 4,
        IteratorIdentity::SliceMut => 5,
    };
    hasher.write(&[it_tag]);
    match boundary_kind {
        StructBoundaryKind::None => hasher.write(&[0]),
        StructBoundaryKind::String => hasher.write(&[1]),
        StructBoundaryKind::Vec(a) => {
            hasher.write(&[2]);
            hash_alloc(hasher, a);
        }
        StructBoundaryKind::Box(a) => {
            hasher.write(&[3]);
            hash_alloc(hasher, a);
        }
        StructBoundaryKind::StdHashMap => hasher.write(&[4]),
        StructBoundaryKind::HostHashMap => hasher.write(&[5]),
        StructBoundaryKind::BTreeMap(a) => {
            hasher.write(&[6]);
            hash_alloc(hasher, a);
        }
        StructBoundaryKind::StdHashSet => hasher.write(&[7]),
        StructBoundaryKind::HostHashSet => hasher.write(&[8]),
        StructBoundaryKind::BTreeSet => hasher.write(&[9]),
        StructBoundaryKind::JsMapEntries => hasher.write(&[10]),
        StructBoundaryKind::JsBTreeMapEntries => hasher.write(&[11]),
        StructBoundaryKind::JsSetEntries => hasher.write(&[12]),
        StructBoundaryKind::JsBTreeSetEntries => hasher.write(&[13]),
        StructBoundaryKind::HostAny => hasher.write(&[14]),
        StructBoundaryKind::JsString => hasher.write(&[15]),
        StructBoundaryKind::JsArray => hasher.write(&[16]),
        StructBoundaryKind::JsUint8Array => hasher.write(&[17]),
        StructBoundaryKind::JsFn => hasher.write(&[18]),
        StructBoundaryKind::Promise => hasher.write(&[19]),
        StructBoundaryKind::TypedPromise => hasher.write(&[20]),
        StructBoundaryKind::Opaque => hasher.write(&[21]),
        StructBoundaryKind::JsObject => hasher.write(&[22]),
        StructBoundaryKind::HostBox => hasher.write(&[23]),
        StructBoundaryKind::DisposableCallback => hasher.write(&[24]),
        StructBoundaryKind::JsCallback => hasher.write(&[25]),
    }
    let wk = match well_known {
        None => 0u8,
        Some(WellKnownAdt::PanicInfo) => 1,
        Some(WellKnownAdt::TwoWaySearcher) => 2,
        Some(WellKnownAdt::RawVec) => 3,
        Some(WellKnownAdt::RawVecInner) => 4,
    };
    hasher.write(&[wk]);
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive canonical + child-TypeId hash over every TypeKind variant"
)]
fn hash_type_kind(
    hasher: &mut Hasher128,
    mut raw: Option<&mut Hasher128>,
    kind: &TypeKind,
    interns: &Interns,
    mut out_children: Option<&mut Vec<TypeId>>,
) {
    match kind {
        TypeKind::Bool => hasher.write(&[0]),
        TypeKind::Char => hasher.write(&[1]),
        TypeKind::Integer { signed, width } => {
            hasher.write(&[2, u8::from(*signed)]);
            hash_int_width(hasher, *width);
        }
        TypeKind::Float(w) => {
            hasher.write(&[3]);
            hash_std(hasher, w);
        }
        TypeKind::Str => hasher.write(&[4]),
        TypeKind::Never => hasher.write(&[5]),
        TypeKind::Tuple(elems) => {
            hasher.write(&[6]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for &el in elems {
                hasher.write(&el.0.to_le_bytes());
                if let Some(ch) = out_children.as_deref_mut() {
                    ch.push(el);
                }
            }
        }
        TypeKind::Array { element, length } => {
            hasher.write(&[7]);
            hasher.write(&element.0.to_le_bytes());
            hasher.write(&length.to_le_bytes());
            if let Some(ch) = out_children {
                ch.push(*element);
            }
        }
        TypeKind::Slice(element) => {
            hasher.write(&[8]);
            hasher.write(&element.0.to_le_bytes());
            if let Some(ch) = out_children {
                ch.push(*element);
            }
        }
        TypeKind::Reference { pointee, mutable } => {
            hasher.write(&[9, u8::from(*mutable)]);
            hasher.write(&pointee.0.to_le_bytes());
            if let Some(ch) = out_children {
                ch.push(*pointee);
            }
        }
        TypeKind::RawPointer { pointee, mutable } => {
            hasher.write(&[10, u8::from(*mutable)]);
            hasher.write(&pointee.0.to_le_bytes());
            if let Some(ch) = out_children {
                ch.push(*pointee);
            }
        }
        TypeKind::FnDef { def, sig, instance } => {
            hasher.write(&[11]);
            hash_def_id(hasher, *def);
            hash_sig_id(hasher, raw.as_deref_mut(), *sig, interns, out_children);
            match instance {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_item_id(hasher, dir.item);
                    if let Some(r) = raw {
                        r.write(&dir.link_name.0.to_le_bytes());
                    }
                    hash_str_id(hasher, dir.link_name, interns, false);
                }
                None => hasher.write(&[0]),
            }
        }
        TypeKind::FnPtr { sig } => {
            hasher.write(&[12]);
            hash_sig_id(hasher, raw, *sig, interns, out_children);
        }
        TypeKind::Dynamic { principal, auto } => {
            hasher.write(&[13]);
            match principal {
                Some(key) => {
                    hasher.write(&[1]);
                    hash_def_id(hasher, key.def);
                    hasher.write(&key.args_hash.to_le_bytes());
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&(auto.len() as u64).to_le_bytes());
            for def in auto {
                hash_def_id(hasher, *def);
            }
        }
        TypeKind::Closure {
            def,
            upvars,
            fn_pointer_shim,
        } => {
            hasher.write(&[14]);
            hash_def_id(hasher, *def);
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for &u in upvars {
                hasher.write(&u.0.to_le_bytes());
                if let Some(ch) = out_children.as_deref_mut() {
                    ch.push(u);
                }
            }
            match fn_pointer_shim {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_item_id(hasher, dir.item);
                    if let Some(r) = raw {
                        r.write(&dir.link_name.0.to_le_bytes());
                    }
                    hash_str_id(hasher, dir.link_name, interns, false);
                }
                None => hasher.write(&[0]),
            }
        }
        TypeKind::CoroutineClosure { def, upvars } => {
            hasher.write(&[15]);
            hash_def_id(hasher, *def);
            hasher.write(&(upvars.len() as u64).to_le_bytes());
            for &u in upvars {
                hasher.write(&u.0.to_le_bytes());
                if let Some(ch) = out_children.as_deref_mut() {
                    ch.push(u);
                }
            }
        }
        TypeKind::Coroutine(coro) => {
            hasher.write(&[16]);
            hash_def_id(hasher, coro.def);
            hasher.write(&(coro.upvars.len() as u64).to_le_bytes());
            for &u in &coro.upvars {
                hasher.write(&u.0.to_le_bytes());
                if let Some(ch) = out_children.as_deref_mut() {
                    ch.push(u);
                }
            }
            hasher.write(&(coro.saved_locals.len() as u64).to_le_bytes());
            for sl in &coro.saved_locals {
                if let Some(r) = raw.as_deref_mut() {
                    r.write(&sl.key.0.to_le_bytes());
                }
                hash_str_id(hasher, sl.key, interns, false);
                hasher.write(&sl.ty.0.to_le_bytes());
                if let Some(ch) = out_children.as_deref_mut() {
                    ch.push(sl.ty);
                }
            }
            hasher.write(&(coro.states.len() as u64).to_le_bytes());
            for st in &coro.states {
                hasher.write(&(st.len() as u64).to_le_bytes());
                for idx in st {
                    hasher.write(&idx.0.to_le_bytes());
                }
            }
        }
        TypeKind::Adt {
            def,
            args,
            abi,
            boundary,
            kind,
        } => {
            hasher.write(&[17]);
            hash_def_id(hasher, *def);
            hasher.write(&(args.len() as u64).to_le_bytes());
            for &a in args {
                hasher.write(&a.0.to_le_bytes());
                if let Some(ch) = out_children.as_deref_mut() {
                    ch.push(a);
                }
            }
            let abi_tag = match abi {
                NominalAbi::Rust => 0u8,
                NominalAbi::C => 1,
                NominalAbi::Transparent => 2,
            };
            let boundary_tag = match boundary {
                PinnedBoundary::None => 0u8,
                PinnedBoundary::Host => 1,
            };
            hasher.write(&[abi_tag, boundary_tag]);
            match kind {
                AdtKind::Struct { name, fields, meta } => {
                    hasher.write(&[0]);
                    if let Some(r) = raw.as_deref_mut() {
                        r.write(&name.0.to_le_bytes());
                    }
                    hash_str_id(hasher, *name, interns, false);
                    hash_field_descriptors(hasher, raw, fields.as_slice(), interns, out_children);
                    hash_struct_meta(hasher, meta);
                }
                AdtKind::Union {
                    name,
                    fields,
                    opaque,
                } => {
                    hasher.write(&[1, u8::from(*opaque)]);
                    if let Some(r) = raw.as_deref_mut() {
                        r.write(&name.0.to_le_bytes());
                    }
                    hash_str_id(hasher, *name, interns, false);
                    hash_field_descriptors(hasher, raw, fields.as_slice(), interns, out_children);
                }
                AdtKind::Enum {
                    variants,
                    tag_layout,
                    result_ok_variant,
                    tag_key,
                    meta,
                } => {
                    hasher.write(&[2]);
                    hasher.write(&(variants.len() as u64).to_le_bytes());
                    for v in variants {
                        if let Some(r) = raw.as_deref_mut() {
                            r.write(&v.name.0.to_le_bytes());
                        }
                        hash_str_id(hasher, v.name, interns, false);
                        hasher.write(&v.logical_discr.to_le_bytes());
                        hash_field_descriptors(
                            hasher,
                            raw.as_deref_mut(),
                            v.fields.as_slice(),
                            interns,
                            out_children.as_deref_mut(),
                        );
                    }
                    match tag_layout {
                        EnumTagLayout::None => hasher.write(&[0]),
                        EnumTagLayout::Direct(w) => {
                            hasher.write(&[1]);
                            hash_int_width(hasher, *w);
                        }
                        EnumTagLayout::Niche(Niche {
                            untagged_variant,
                            niche_field,
                            niche_start,
                            valid_range,
                        }) => {
                            hasher.write(&[2]);
                            hasher.write(&untagged_variant.as_u32().to_le_bytes());
                            hasher.write(&(niche_field.len() as u64).to_le_bytes());
                            for f in niche_field {
                                hasher.write(&f.as_u32().to_le_bytes());
                            }
                            hasher.write(&niche_start.to_le_bytes());
                            hasher.write(&valid_range.0.to_le_bytes());
                            hasher.write(&valid_range.1.to_le_bytes());
                        }
                    }
                    hash_opt_u32(hasher, result_ok_variant.map(|v| v.as_u32()));
                    match *tag_key {
                        Some(s) => {
                            hasher.write(&[1]);
                            if let Some(r) = raw {
                                r.write(&s.0.to_le_bytes());
                            }
                            hash_str_id(hasher, s, interns, false);
                        }
                        None => hasher.write(&[0]),
                    }
                    let EnumMeta {
                        structural_eq,
                        boundary_kind,
                    } = *meta;
                    let eb_tag = match boundary_kind {
                        EnumBoundaryKind::None => 0u8,
                        EnumBoundaryKind::Option => 1,
                        EnumBoundaryKind::Result => 2,
                        EnumBoundaryKind::Opaque => 3,
                    };
                    hasher.write(&[u8::from(structural_eq), eb_tag]);
                }
                AdtKind::Opaque => hasher.write(&[3]),
            }
        }
        TypeKind::Foreign(def) => {
            hasher.write(&[18]);
            hash_def_id(hasher, *def);
        }
        TypeKind::Pattern(base) => {
            hasher.write(&[19]);
            hasher.write(&base.0.to_le_bytes());
            if let Some(ch) = out_children {
                ch.push(*base);
            }
        }
        TypeKind::Opaque => hasher.write(&[20]),
    }
}

fn hash_linkage(hasher: &mut Hasher128, linkage: &Linkage) {
    match linkage {
        Linkage::Internal => hasher.write(&[0]),
        Linkage::Fixed { name } => {
            hasher.write(&[1]);
            hash_str_lp(hasher, name.as_str());
        }
        Linkage::Rooted { name } => {
            hasher.write(&[2]);
            hash_str_lp(hasher, name.as_str());
        }
        Linkage::Exported { name, chunk } => {
            hasher.write(&[3]);
            hash_str_lp(hasher, name.as_str());
            match chunk {
                Some(c) => {
                    hasher.write(&[1]);
                    hash_str_lp(hasher, c);
                }
                None => hasher.write(&[0]),
            }
        }
    }
}

fn hash_item_kind(hasher: &mut Hasher128, kind: ItemKind) {
    let tag = match kind {
        ItemKind::Fn => 0u8,
        ItemKind::Static => 1,
        ItemKind::Vtable => 2,
        ItemKind::Alloc => 3,
        ItemKind::Import => 4,
        ItemKind::Const => 5,
    };
    hasher.write(&[tag]);
}

fn hash_allocator_provider(hasher: &mut Hasher128, provider: AllocatorProvider) {
    let tag = match provider {
        AllocatorProvider::Unknown => 0u8,
        AllocatorProvider::Default => 1,
        AllocatorProvider::Custom => 2,
        AllocatorProvider::Conflict => 3,
    };
    hasher.write(&[tag]);
}

pub(crate) fn hash_body_semantic(hasher: &mut Hasher128, semantic: BodySemantic) {
    match semantic {
        BodySemantic::Ordinary => hasher.write(&[0]),
        BodySemantic::DropGlue { ty, loop_bound } => {
            let lb = match loop_bound {
                DropGlueLoop::General => 0u8,
                DropGlueLoop::BoundedStd => 1,
            };
            hasher.write(&[1, lb]);
            hasher.write(&ty.0.to_le_bytes());
        }
        BodySemantic::Standard(op) => {
            hasher.write(&[2]);
            hash_std(hasher, &op);
        }
        BodySemantic::PanicImpl => hasher.write(&[3]),
        BodySemantic::JsExportOut => hasher.write(&[4]),
        BodySemantic::JsExport => hasher.write(&[5]),
        BodySemantic::JsMarshalToJs => hasher.write(&[6]),
        BodySemantic::JsMarshalFromJs => hasher.write(&[7]),
        BodySemantic::JsCodecToJs => hasher.write(&[8]),
        BodySemantic::JsCodecFromJs => hasher.write(&[9]),
        BodySemantic::StdContainerDrop => hasher.write(&[10]),
        BodySemantic::JsExportUnchecked => hasher.write(&[11]),
    }
}

fn hash_synthesized(hasher: &mut Hasher128, synth: Option<&SynthesizedItem>) {
    match synth {
        None => hasher.write(&[0]),
        Some(SynthesizedItem::AllocShim { params, body }) => {
            hasher.write(&[1]);
            hasher.write(&(params.len() as u64).to_le_bytes());
            for p in params {
                hash_str_lp(hasher, p);
            }
            match body {
                AllocShimBody::Empty => hasher.write(&[0]),
                AllocShimBody::Runtime { member, returns } => {
                    hasher.write(&[1, u8::from(*returns)]);
                    hash_str_lp(hasher, member);
                }
                AllocShimBody::Forward { callee, returns } => {
                    hasher.write(&[2, u8::from(*returns)]);
                    hash_str_lp(hasher, callee.as_str());
                }
            }
        }
        Some(SynthesizedItem::ExternImport {
            exported_name,
            module,
        }) => {
            hasher.write(&[2]);
            hash_str_lp(hasher, exported_name);
            hash_str_lp(hasher, module);
        }
        Some(SynthesizedItem::GlobalAsmPoison { message }) => {
            hasher.write(&[3]);
            hash_str_lp(hasher, message);
        }
    }
}

pub(crate) fn hash_semantic_key(hasher: &mut Hasher128, key: &SemanticKey) {
    hash_str_lp(hasher, key.link_name.as_str());
    match key.item {
        Some(id) => {
            hasher.write(&[1]);
            hash_item_id(hasher, id);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_abi_signature(hasher: &mut Hasher128, abi: AbiSignature) {
    let AbiSignature {
        parameters,
        caller_location,
        spread,
        inline,
    } = abi;
    hasher.write(&parameters.to_le_bytes());
    hasher.write(&[u8::from(caller_location)]);
    match spread {
        Some(SpreadArgument { local, arity }) => {
            hasher.write(&[1]);
            hasher.write(&local.0.to_le_bytes());
            hasher.write(&arity.to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
    let hint_tag = match inline {
        InlineHint::None => 0u8,
        InlineHint::Hint => 1,
        InlineHint::Always => 2,
        InlineHint::Never => 3,
    };
    hasher.write(&[hint_tag]);
}

fn hash_opt_abi_signature(hasher: &mut Hasher128, abi: Option<AbiSignature>) {
    match abi {
        Some(a) => {
            hasher.write(&[1]);
            hash_abi_signature(hasher, a);
        }
        None => hasher.write(&[0]),
    }
}

fn hash_opt_physical_summary(hasher: &mut Hasher128, phys: Option<&PhysicalSummary>) {
    match phys {
        Some(p) => {
            hasher.write(&[1]);
            hasher.write(&p.format.to_le_bytes());
            hash_item_id(hasher, p.item);
            hasher.write(&p.semantic_hash.to_bytes());
            hasher.write(&(p.parameters.len() as u64).to_le_bytes());
            for param in &p.parameters {
                hasher.write(&param.ty.0.to_le_bytes());
            }
            hasher.write(&p.result.ty.0.to_le_bytes());
            hasher.write(&(p.calls.len() as u64).to_le_bytes());
        }
        None => hasher.write(&[0]),
    }
}

fn hash_item_metadata_base(hasher: &mut Hasher128, name: &JsName, item: &LinkItem) {
    hash_str_lp(hasher, name.as_str());
    hash_item_kind(hasher, item.kind);
    hash_linkage(hasher, &item.linkage);
    hash_allocator_provider(hasher, item.allocator_provider);
    hash_str_lp(hasher, &item.debug_path);
    hash_str_lp(hasher, &item.crate_name);
    hash_synthesized(hasher, item.synthesized.as_ref());
}

fn hash_item_metadata(hasher: &mut Hasher128, name: &JsName, item: &LinkItem) {
    hash_item_metadata_base(hasher, name, item);
    match item.jir.semantic() {
        Some(sem) => {
            hasher.write(&[1]);
            hash_body_semantic(hasher, sem);
        }
        None => hasher.write(&[0]),
    }
}

/// Decode-invariant item metadata hash for non-`funcs` items (`Decoded` == `EvictedFn` ==
/// `Encoded`).
///
/// For `ItemKind::Fn` items with a canonical `ItemSummary::semantic_hash()`, `semantic_hash`
/// already canonically hashes `BodySemantic` (including `StandardOperation` and `DropGlue`), so
/// we avoid reading decode-dependent `item.jir.semantic()` (which is `Some` on `Decoded`/`EvictedFn`
/// and `None` on `Encoded`).
fn hash_non_fn_item_metadata(hasher: &mut Hasher128, name: &JsName, item: &LinkItem) {
    hash_item_metadata_base(hasher, name, item);
    if item.kind == ItemKind::Fn {
        if let Some(summary) = item.jir.summary() {
            if let Some(sh) = summary.semantic_hash().filter(|h| *h != Hash128::default()) {
                if item
                    .jir
                    .body_item_id()
                    .is_none_or(|id| summary.key.item == Some(id))
                {
                    hasher.write(&[2]);
                    hash_semantic_key(hasher, &summary.key);
                    hasher.write(&sh.to_bytes());
                    match summary.thin().and_then(ThinSummary::drop_glue_ty) {
                        Some(dg) => {
                            hasher.write(&[1]);
                            hasher.write(&dg.0.to_le_bytes());
                        }
                        None => hasher.write(&[0]),
                    }
                    return;
                }
            }
        }
    }
    match item.jir.semantic() {
        Some(sem) => {
            hasher.write(&[1]);
            hash_body_semantic(hasher, sem);
        }
        None => hasher.write(&[0]),
    }
}

fn collect_item_summary_types(item: &LinkItem, out_tys: &mut Vec<TypeId>) {
    let has_thin_fn = item
        .jir
        .summary()
        .and_then(|s| s.thin())
        .is_some_and(|t| matches!(t.kind, ThinSummaryKind::Function(_)));
    if !has_thin_fn {
        if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
            out_tys.push(ty);
        }
    }
    if let Some(summary) = item.jir.summary() {
        if let Some(phys) = summary.physical() {
            for p in &phys.parameters {
                out_tys.push(p.ty);
            }
            out_tys.push(phys.result.ty);
        }
        if let Some(thin) = summary.thin() {
            match &thin.kind {
                ThinSummaryKind::Function(tfs) => {
                    if let Some(dg) = tfs.drop_glue_ty {
                        out_tys.push(dg);
                    }
                    out_tys.extend(tfs.enum_escape_types.iter().copied());
                }
                ThinSummaryKind::Vtable(tv) => {
                    out_tys.push(tv.concrete);
                }
                ThinSummaryKind::Static => {}
            }
        }
    }
}

struct NonFnWorkEntry<'a> {
    name: &'a JsName,
    item: Option<&'a LinkItem>,
    had_declined_func: bool,
    u_full_canon: Option<Hash128>,
}

enum NonFnClosureStep<'a> {
    Ready(u8, Hash128),
    NeedsCacheProbe {
        key: Hash128,
        interns: &'a Interns,
        roots: Vec<TypeId>,
    },
}

struct PartialNonFnHash<'a> {
    base_hash: Hash128,
    closure: NonFnClosureStep<'a>,
}

#[expect(
    clippy::too_many_lines,
    reason = "decode-invariant per-item non-Fn hash supporting canonical summaries and exact Body fallbacks"
)]
fn hash_non_fn_entry_partial<'a>(
    entry: &NonFnWorkEntry<'a>,
    prehashed_map: &BTreeMap<InternsKey<'a>, PrehashedInterns>,
    use_closure_cache: bool,
    trust_unmutated_vtables: bool,
    scratch: &mut TypeWalkScratch,
) -> PartialNonFnHash<'a> {
    let Some(item) = entry.item else {
        let mut h = Hasher128::new();
        h.write(&[255]);
        hash_str_lp(&mut h, entry.name.as_str());
        return PartialNonFnHash {
            base_hash: h.finish(),
            closure: NonFnClosureStep::Ready(0, Hash128::default()),
        };
    };
    let mut h = Hasher128::new();
    h.write(&[u8::from(entry.had_declined_func)]);
    hash_non_fn_item_metadata(&mut h, entry.name, item);
    hash_name_set(&mut h, &item.refs);
    h.write(&(item.zombies.len() as u64).to_le_bytes());
    let Some(interns) = item.jir.interns() else {
        h.write(&[0]);
        return PartialNonFnHash {
            base_hash: h.finish(),
            closure: NonFnClosureStep::Ready(0, Hash128::default()),
        };
    };

    h.write(&[1]);
    let pre = prehashed_map.get(&InternsKey::of(interns));
    let mut roots: Vec<TypeId> = Vec::new();
    collect_item_summary_types(item, &mut roots);
    let mut walked_all_types = true;

    let canonical_summary = item.jir.summary().and_then(|s| {
        let sh = s.semantic_hash().filter(|h| *h != Hash128::default())?;
        let thin = s.thin().filter(|t| t.has_canonical_hashes())?;
        Some((s, sh, thin))
    });

    let mut handled_canonical = false;
    if let Some((summary, sh, thin)) = canonical_summary {
        let id_unmodified = item
            .jir
            .body_item_id()
            .is_none_or(|id| summary.key.item == Some(id));
        if id_unmodified {
            match &thin.kind {
                ThinSummaryKind::Function(tfs) if item.kind == ItemKind::Fn => {
                    h.write(&[6]);
                    hash_semantic_key(&mut h, &summary.key);
                    h.write(&sh.to_bytes());
                    h.write(&thin.types_hash.to_bytes());
                    h.write(&thin.flags.bits().to_le_bytes());
                    hash_opt_abi_signature(&mut h, summary.abi());
                    hash_opt_physical_summary(&mut h, summary.physical());
                    match tfs.drop_glue_ty {
                        Some(dg) => {
                            h.write(&[1]);
                            h.write(&dg.0.to_le_bytes());
                        }
                        None => h.write(&[0]),
                    }
                    h.write(&(tfs.enum_escape_types.len() as u64).to_le_bytes());
                    for &ty in &tfs.enum_escape_types {
                        h.write(&ty.0.to_le_bytes());
                    }
                    handled_canonical = true;
                }
                ThinSummaryKind::Static if item.kind == ItemKind::Static => {
                    h.write(&[7]);
                    hash_semantic_key(&mut h, &summary.key);
                    h.write(&sh.to_bytes());
                    h.write(&thin.types_hash.to_bytes());
                    h.write(&thin.flags.bits().to_le_bytes());
                    handled_canonical = true;
                }
                ThinSummaryKind::Vtable(tv) if item.kind == ItemKind::Vtable => {
                    // Only `fat_region::remap_vtable_item` mutates decoded `Body::Vtable`s
                    // in-place; Pre-O and Post-O (before `fat_region`) may trust unmutated
                    // decoded vtables while `StageFnDigests::compute` / incremental Post-ABI
                    // fail closed via `semantic_hash(body, interns) == sh`.
                    let vtable_unmutated = if trust_unmutated_vtables {
                        matches!(item.jir.body(), None | Some(Body::Vtable(_)))
                    } else {
                        match item.jir.body() {
                            None => true,
                            Some(b @ Body::Vtable(_)) => {
                                mires_object::jir::summary::semantic_hash(b, interns) == sh
                            }
                            Some(Body::Function(_) | Body::Static(_)) => false,
                        }
                    };
                    if vtable_unmutated {
                        h.write(&[8]);
                        hash_semantic_key(&mut h, &summary.key);
                        h.write(&sh.to_bytes());
                        h.write(&thin.types_hash.to_bytes());
                        h.write(&thin.flags.bits().to_le_bytes());
                        h.write(&tv.concrete.0.to_le_bytes());
                        match tv.trait_ref {
                            Some(tr) => {
                                h.write(&[1]);
                                hash_def_id(&mut h, tr.def);
                                h.write(&tr.args_hash.to_le_bytes());
                            }
                            None => h.write(&[0]),
                        }
                        h.write(&(tv.methods.len() as u64).to_le_bytes());
                        for m in &tv.methods {
                            match m {
                                Some(mn) => {
                                    h.write(&[1]);
                                    hash_str_lp(&mut h, mn.as_str());
                                }
                                None => h.write(&[0]),
                            }
                        }
                        handled_canonical = true;
                    }
                }
                ThinSummaryKind::Function(_)
                | ThinSummaryKind::Static
                | ThinSummaryKind::Vtable(_) => {}
            }
        }
    }

    if !handled_canonical {
        if let Some(body) = item.jir.body() {
            match body {
                Body::Static(st) => {
                    h.write(&[1, u8::from(st.mutable)]);
                    hash_item_id(&mut h, st.item);
                    h.write(&st.ty.0.to_le_bytes());
                    roots.push(st.ty);
                    hash_const_tree(
                        &mut h,
                        &st.init,
                        interns,
                        false,
                        StrEraseMode::None,
                        Some(&mut roots),
                    );
                }
                Body::Vtable(vt) => {
                    h.write(&[2]);
                    hash_item_id(&mut h, vt.item);
                    h.write(&vt.concrete.0.to_le_bytes());
                    h.write(&vt.size.to_le_bytes());
                    h.write(&vt.align.get().to_le_bytes());
                    roots.push(vt.concrete);
                    match vt.trait_ref {
                        Some(tr) => {
                            h.write(&[1]);
                            hash_def_id(&mut h, tr.def);
                            h.write(&tr.args_hash.to_le_bytes());
                        }
                        None => h.write(&[0]),
                    }
                    match vt.drop_in_place {
                        Some(dg) => {
                            h.write(&[1]);
                            hash_item_id(&mut h, dg.item);
                            hash_str_id(&mut h, dg.link_name, interns, false);
                        }
                        None => h.write(&[0]),
                    }
                    h.write(&(vt.methods.len() as u64).to_le_bytes());
                    for m in &vt.methods {
                        match m {
                            VtableMethod::Method(d) => {
                                h.write(&[0]);
                                hash_item_id(&mut h, d.item);
                                hash_str_id(&mut h, d.link_name, interns, false);
                            }
                            VtableMethod::Vacant => h.write(&[1]),
                            VtableMethod::TraitVPtr(vtable) => {
                                h.write(&[2]);
                                hash_str_id(&mut h, *vtable, interns, false);
                            }
                        }
                    }
                }
                Body::Function(f) => {
                    h.write(&[3]);
                    hash_item_id(&mut h, f.item);
                    hash_signature(&mut h, &f.signature);
                    h.write(&mires_object::jir::summary::semantic_hash(body, interns).to_bytes());
                    roots.extend(f.signature.arguments.iter().copied());
                    roots.push(f.signature.result);
                    for local in f.locals.iter() {
                        roots.push(local.ty);
                    }
                }
            }
        } else if let Some(sig) = item.jir.fn_signature() {
            h.write(&[4]);
            hash_signature(&mut h, sig);
            roots.extend(sig.arguments.iter().copied());
            roots.push(sig.result);
        } else if item.kind == ItemKind::Vtable {
            if let Some(ThinSummaryKind::Vtable(tv)) =
                item.jir.summary().and_then(|s| s.thin()).map(|t| &t.kind)
            {
                h.write(&[5]);
                h.write(&tv.concrete.0.to_le_bytes());
                match tv.trait_ref {
                    Some(tr) => {
                        h.write(&[1]);
                        hash_def_id(&mut h, tr.def);
                        h.write(&tr.args_hash.to_le_bytes());
                    }
                    None => h.write(&[0]),
                }
                h.write(&(tv.methods.len() as u64).to_le_bytes());
                for m in &tv.methods {
                    match m {
                        Some(mn) => {
                            h.write(&[1]);
                            hash_str_lp(&mut h, mn.as_str());
                        }
                        None => h.write(&[0]),
                    }
                }
            } else {
                h.write(&[0]);
                walked_all_types = false;
            }
        } else {
            h.write(&[0]);
            walked_all_types = false;
        }
    }

    let base_hash = h.finish();
    let closure = if walked_all_types {
        if let Some(p) = pre {
            NonFnClosureStep::Ready(1, p.closure_digest(&roots, interns, scratch))
        } else if roots.is_empty() {
            NonFnClosureStep::Ready(1, compute_single_closure_digest(&roots, interns))
        } else if let (true, Some(full_canon)) = (use_closure_cache, entry.u_full_canon) {
            roots.sort_unstable();
            roots.dedup();
            let mut ck = Hasher128::new();
            ck.write(b"mires.post_o_cache.non_fn_closure.v1\0");
            ck.write(&full_canon.to_bytes());
            ck.write(&(roots.len() as u64).to_le_bytes());
            for &ty in &roots {
                ck.write(&ty.0.to_le_bytes());
            }
            NonFnClosureStep::NeedsCacheProbe {
                key: ck.finish(),
                interns,
                roots,
            }
        } else {
            NonFnClosureStep::Ready(1, compute_single_closure_digest(&roots, interns))
        }
    } else {
        // Fail closed: body kind was not explicitly walked, so hash the full `TypeTable`.
        let fc = if let Some(p) = pre {
            p.universe.full_canon
        } else if let Some(full_canon) = entry.u_full_canon {
            full_canon
        } else {
            build_universe_only(interns, false).full_canon
        };
        NonFnClosureStep::Ready(2, fc)
    };
    PartialNonFnHash { base_hash, closure }
}

/// Deterministic, order-preserving parallel non-Fn digest builder with single-lock batched
/// `non_fn_closure_digests` probing.
///
/// Produces bit-identical output across 1 vs N threads and across cached vs uncached paths.
fn hash_non_fn_entries_parallel<'a>(
    entries: &[NonFnWorkEntry<'a>],
    prehashed_map: &BTreeMap<InternsKey<'a>, PrehashedInterns>,
    cache: Option<&PostOB1MemCache>,
    trust_unmutated_vtables: bool,
) -> Hash128 {
    let use_closure_cache = cache.is_some();
    let run_chunk = |chunk: &[NonFnWorkEntry<'a>]| -> Vec<PartialNonFnHash<'a>> {
        let mut scratch = TypeWalkScratch::new();
        let mut out = Vec::with_capacity(chunk.len());
        for entry in chunk {
            out.push(hash_non_fn_entry_partial(
                entry,
                prehashed_map,
                use_closure_cache,
                trust_unmutated_vtables,
                &mut scratch,
            ));
        }
        out
    };

    let mut partials: Vec<PartialNonFnHash<'a>> =
        if entries.len() > 256 && crate::par::num_threads() > 1 {
            let chunk_size = (entries.len() / (crate::par::num_threads() * 4)).clamp(64, 512);
            let chunks: Vec<&[NonFnWorkEntry<'a>]> = entries.chunks(chunk_size).collect();
            crate::par::map(&chunks, |c| run_chunk(c))
                .into_iter()
                .flatten()
                .collect()
        } else {
            run_chunk(entries)
        };

    if let Some(cache) = cache {
        let mut probe_positions: Vec<usize> = Vec::new();
        let mut probe_keys: Vec<Hash128> = Vec::new();
        for (idx, p) in partials.iter().enumerate() {
            if let NonFnClosureStep::NeedsCacheProbe { key, .. } = p.closure {
                probe_positions.push(idx);
                probe_keys.push(key);
            }
        }
        if !probe_keys.is_empty() {
            let hits = cache.get_non_fn_closure_digests_batch(&probe_keys);
            let mut misses: Vec<(usize, Hash128, &'a Interns, Vec<TypeId>)> = Vec::new();
            for (pos, hit_opt) in probe_positions.into_iter().zip(hits) {
                if let Some(digest) = hit_opt {
                    partials[pos].closure = NonFnClosureStep::Ready(1, digest);
                } else if let NonFnClosureStep::NeedsCacheProbe {
                    key,
                    interns,
                    roots,
                } = std::mem::replace(
                    &mut partials[pos].closure,
                    NonFnClosureStep::Ready(0, Hash128::default()),
                ) {
                    misses.push((pos, key, interns, roots));
                }
            }
            if !misses.is_empty() {
                let computed: Vec<(usize, Hash128, Hash128)> =
                    if misses.len() > 16 && crate::par::num_threads() > 1 {
                        crate::par::map_owned(misses, |(pos, key, interns, roots)| {
                            (pos, key, compute_single_closure_digest(&roots, interns))
                        })
                    } else {
                        misses
                            .into_iter()
                            .map(|(pos, key, interns, roots)| {
                                (pos, key, compute_single_closure_digest(&roots, interns))
                            })
                            .collect()
                    };
                let mut to_insert: Vec<(Hash128, Hash128)> = Vec::with_capacity(computed.len());
                for (pos, key, digest) in computed {
                    partials[pos].closure = NonFnClosureStep::Ready(1, digest);
                    to_insert.push((key, digest));
                }
                cache.insert_non_fn_closure_digests_batch(to_insert);
            }
        }
    }

    let mut non_fn_h = Hasher128::new();
    non_fn_h.write(b"mires.post_o_cache.non_fn.v4\0");
    non_fn_h.write(&exe_fingerprint().to_bytes());
    non_fn_h.write(&(partials.len() as u64).to_le_bytes());
    for p in partials {
        non_fn_h.write(&p.base_hash.to_bytes());
        match p.closure {
            NonFnClosureStep::Ready(tag, ty_h) => {
                non_fn_h.write(&[tag]);
                non_fn_h.write(&ty_h.to_bytes());
            }
            NonFnClosureStep::NeedsCacheProbe { .. } => {
                unreachable!("invariant: all NeedsCacheProbe steps resolved before folding");
            }
        }
    }
    non_fn_h.finish()
}

pub(crate) fn hash_signature_pub(hasher: &mut Hasher128, sig: &Signature) {
    hash_signature(hasher, sig);
}

fn hash_signature(hasher: &mut Hasher128, sig: &Signature) {
    hash_abi_signature(hasher, sig.abi);
    hasher.write(&(sig.arguments.len() as u64).to_le_bytes());
    for &arg in &sig.arguments {
        hasher.write(&arg.0.to_le_bytes());
    }
    hasher.write(&sig.result.0.to_le_bytes());
}

fn hash_caller_location(
    hasher: &mut Hasher128,
    loc: CallerLocation,
    interns: &Interns,
    include_raw: bool,
) {
    match loc {
        CallerLocation::None => hasher.write(&[0]),
        CallerLocation::Site(sf) => {
            hasher.write(&[1]);
            hash_source_fact_id(hasher, sf, interns, include_raw);
        }
        CallerLocation::Forward => hasher.write(&[2]),
        CallerLocation::NotTracked => hasher.write(&[3]),
    }
}

fn hash_host_payload(
    hasher: &mut Hasher128,
    payload: &HostPayload,
    interns: &Interns,
    include_raw: bool,
) {
    match payload {
        HostPayload::Extern(id) => {
            hasher.write(&[0]);
            hash_bytes_id(hasher, *id, interns, include_raw);
        }
        HostPayload::Block(id) => {
            hasher.write(&[1]);
            hash_bytes_id(hasher, *id, interns, include_raw);
        }
        HostPayload::Marker {
            section,
            def,
            helpers,
        } => {
            hasher.write(&[2]);
            hash_str_id(hasher, *section, interns, include_raw);
            hash_def_id(hasher, *def);
            hasher.write(&(helpers.len() as u64).to_le_bytes());
            for &(key, helper) in helpers {
                hash_str_id(hasher, key, interns, include_raw);
                hash_item_id(hasher, helper.item);
                hash_str_id(hasher, helper.link_name, interns, include_raw);
            }
        }
        HostPayload::Map { marker } => {
            hasher.write(&[3]);
            hash_str_id(hasher, *marker, interns, include_raw);
        }
    }
}

fn hash_static_path<'a>(
    hasher: &mut Hasher128,
    len: usize,
    steps: impl IntoIterator<Item = &'a StaticStep>,
    interns: &Interns,
    include_raw: bool,
) {
    hasher.write(&(len as u64).to_le_bytes());
    for step in steps {
        match *step {
            StaticStep::Field(s) => {
                hasher.write(&[0]);
                hash_str_id(hasher, s, interns, include_raw);
            }
            StaticStep::Index(i) => {
                hasher.write(&[1]);
                hasher.write(&i.to_le_bytes());
            }
        }
    }
}

fn is_marker_like_str(s: &str) -> bool {
    s.starts_with("__") || s.starts_with("mires") || s.starts_with("react") || s.starts_with("$$")
}

fn is_react_reserved_key_str(s: &str) -> bool {
    s.is_empty()
        || is_marker_like_str(s)
        || s.contains("__miresRefreshRegister")
        || matches!(
            s,
            "type" | "key" | "ref" | "props" | "length" | "displayName"
        )
}

#[inline]
fn is_sentinel_scalar_bits(bits: u128, width: IntWidth) -> bool {
    let max_bits = match width {
        IntWidth::W8 => u128::from(u8::MAX),
        IntWidth::W16 => u128::from(u16::MAX),
        IntWidth::W32 => u128::from(u32::MAX),
        IntWidth::W64 => u128::from(u64::MAX),
        IntWidth::W128 => u128::MAX,
    };
    bits == max_bits
}

/// Returns `true` iff IEEE-754 `bits` for `fw` represents a normal, finite float other than
/// `+/-1.0` (strictly preserving `+0.0`, `-0.0`, `1.0`, `-1.0`, `NaN`, `+/-Inf`, subnormals, and
/// non-32/64-bit floats).
#[inline]
fn is_safe_erasable_float_bits(bits: u128, fw: FloatWidth) -> bool {
    match fw {
        FloatWidth::F32 => {
            if bits > u128::from(u32::MAX) {
                return false;
            }
            let v = f32::from_bits(bits as u32);
            v.is_normal() && v != 1.0 && v != -1.0
        }
        FloatWidth::F64 => {
            if bits > u128::from(u64::MAX) {
                return false;
            }
            let v = f64::from_bits(bits as u64);
            v.is_normal() && v != 1.0 && v != -1.0
        }
        FloatWidth::F16 | FloatWidth::F128 => false,
    }
}

/// Unified primitive scalar erasability predicate shared by `DualBodyCtx` (fast presence flag)
/// and `hash_op` (equivalence erasure).
fn is_erasable_prim_scalar(
    interns: &Interns,
    ty: TypeId,
    bits: u128,
    width: IntWidth,
    is_bitand: bool,
) -> bool {
    let peeled = interns.types.peeled(ty);
    match interns.types.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Float(fw)) => is_safe_erasable_float_bits(bits, *fw),
        Some(TypeKind::Integer { .. } | TypeKind::Bool | TypeKind::Char) => {
            bits > 8 && !is_sentinel_scalar_bits(bits, width) && !(is_bitand && bits <= 63)
        }
        Some(
            TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::Foreign(_),
        )
        | None => false,
    }
}

fn is_pure_prim_scalar_ty(interns: &Interns, ty: TypeId) -> bool {
    let peeled = interns.types.peeled(ty);
    matches!(
        interns.types.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Integer { .. } | TypeKind::Float(_) | TypeKind::Bool | TypeKind::Char)
    )
}

/// Returns `true` iff `ty` peels to `Float(_)` or a non-empty `Struct`/`Tuple`/`Array` whose
/// non-ZST leaf fields are strictly `Float(_)` (e.g., `Complex<f64>`, `(f64, f64)`, `[f32; 4]`).
fn is_all_float_ty(interns: &Interns, ty: TypeId) -> bool {
    const MAX_STEPS: usize = 32;
    let types = &interns.types;
    let mut stack = vec![ty];
    let mut saw_float = false;
    let mut steps = 0usize;
    while let Some(cur) = stack.pop() {
        steps += 1;
        if steps > MAX_STEPS {
            return false;
        }
        let peeled = types.peeled(cur);
        let Some(desc) = types.get(peeled) else {
            return false;
        };
        if desc.layout.is_zst() {
            continue;
        }
        match &desc.kind {
            TypeKind::Float(_) => saw_float = true,
            TypeKind::Tuple(elems) => {
                for &el in elems {
                    stack.push(el);
                }
            }
            TypeKind::Array { element, length } => {
                if *length == 0 {
                    continue;
                }
                stack.push(*element);
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for f in fields {
                    stack.push(f.ty);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::Foreign(_) => return false,
        }
    }
    saw_float
}

/// Returns `true` iff `ty` is an immutable `&T` where `is_all_float_ty(T)` holds.
fn is_immutable_all_float_ref_ty(interns: &Interns, ty: TypeId) -> bool {
    let peeled = interns.types.peeled(ty);
    matches!(
        interns.types.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if is_all_float_ty(interns, *pointee)
    )
}

/// Returns `true` iff `ty` is an immutable `&T`, `&[T; N]`, or `&[T]` safe to pass by reference
/// to a `plain_ordinary_direct` callee without tainting non-sentinel scalars inside `T` (`W32`
/// integer `usize`/`u32`/`i32` or `is_all_float_ty`; excludes `&mut`, raw pointers, `u8`/`i8`,
/// `u16`/`i16`, `u64`/`i64`, `str`, and general ADTs).
fn is_safe_ordinary_prim_ref_arg(interns: &Interns, ty: TypeId) -> bool {
    let types = &interns.types;
    let peeled = types.peeled(ty);
    let Some(TypeKind::Reference {
        pointee,
        mutable: false,
    }) = types.get(peeled).map(|d| &d.kind)
    else {
        return false;
    };
    let is_safe_elem = |el: TypeId| -> bool {
        let ep = types.peeled(el);
        matches!(
            types.get(ep).map(|d| &d.kind),
            Some(TypeKind::Integer {
                width: IntWidth::W32,
                ..
            })
        ) || is_all_float_ty(interns, ep)
    };
    let pt = types.peeled(*pointee);
    if is_safe_elem(pt) {
        return true;
    }
    match types.get(pt).map(|d| &d.kind) {
        Some(TypeKind::Array { element, .. } | TypeKind::Slice(element)) => is_safe_elem(*element),
        Some(
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::Foreign(_),
        )
        | None => false,
    }
}

/// Returns `true` (fail-closed) if `ty` may carry byte (`u8`/`i8`), UTF-16 (`u16`/`i16`),
/// 64-bit integer (`u64`/`i64`), `str`, pointer/ref, enum/union, or unknown leaf data relevant to
/// `byte_views`, `utf16_str`, `flat_i64_array`, `str_provenance`, or `host_str_region`.
fn is_byte_utf16_i64_or_str_elem(interns: &Interns, ty: TypeId) -> bool {
    const MAX_STEPS: usize = 32;
    let types = &interns.types;
    let mut stack = vec![ty];
    let mut steps = 0usize;
    while let Some(cur) = stack.pop() {
        steps += 1;
        if steps > MAX_STEPS {
            return true;
        }
        let peeled = types.peeled(cur);
        let Some(desc) = types.get(peeled) else {
            return true;
        };
        if desc.layout.is_zst() {
            continue;
        }
        match &desc.kind {
            TypeKind::Float(_)
            | TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer {
                width: IntWidth::W32,
                ..
            } => {}
            TypeKind::Tuple(elems) => {
                for &el in elems {
                    stack.push(el);
                }
            }
            TypeKind::Array { element, length } => {
                if *length > 0 {
                    stack.push(*element);
                }
            }
            TypeKind::Adt {
                kind: AdtKind::Struct { fields, .. },
                ..
            } => {
                for f in fields {
                    stack.push(f.ty);
                }
            }
            TypeKind::Integer {
                width: IntWidth::W8 | IntWidth::W16 | IntWidth::W64 | IntWidth::W128,
                ..
            }
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Slice(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Adt {
                kind: AdtKind::Enum { .. } | AdtKind::Union { .. } | AdtKind::Opaque,
                ..
            }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::Foreign(_) => return true,
        }
    }
    false
}

/// Returns `true` iff `BorrowView { root, path, .. }` indexes exclusively into dynamic
/// `TypeKind::Slice(elem)` containers whose `elem` is NOT byte/u16/i64/str-sensitive
/// (e.g. `harm_buf[bin]` on `&[Complex<f64>]`). Fixed-size `[T; N]` arrays fail closed.
fn is_safe_slice_index_borrow(func: &Func, interns: &Interns, root: Root, path: &[Proj]) -> bool {
    let mut cur_ty = match root {
        Root::Value(v) => match func.values.get(v) {
            Some(vd) => vd.ty,
            None => return false,
        },
        Root::Cell(c) => match func.cells.get(c) {
            Some(cd) => cd.ty,
            None => return false,
        },
    };
    let types = &interns.types;
    let mut saw_index = false;
    let mut active_variant: Option<u32> = None;
    for proj in path {
        let peeled = types.peeled(cur_ty);
        let Some(desc) = types.get(peeled) else {
            return false;
        };
        match *proj {
            Proj::Deref => {
                active_variant = None;
                match desc.kind {
                    TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                        cur_ty = pointee;
                    }
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Tuple(_)
                    | TypeKind::Array { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::CoroutineClosure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::Opaque
                    | TypeKind::Foreign(_) => return false,
                }
            }
            Proj::Downcast { variant } => {
                active_variant = Some(variant);
            }
            Proj::Field { field: idx, ty: _ } => {
                let idx_u = idx as usize;
                let field_idx = mires_object::jir::types::FieldIdx(idx);
                let next_ty = match &desc.kind {
                    TypeKind::Tuple(elems) => elems.get(idx_u).copied(),
                    TypeKind::Adt {
                        kind: AdtKind::Struct { fields, .. },
                        ..
                    } => fields.get(field_idx).map(|f| f.ty),
                    TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } => active_variant
                        .and_then(|v| variants.get(mires_object::jir::types::VariantIdx(v)))
                        .and_then(|var| var.fields.get(field_idx))
                        .map(|f| f.ty),
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Array { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::CoroutineClosure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::Adt {
                        kind: AdtKind::Union { .. } | AdtKind::Opaque,
                        ..
                    }
                    | TypeKind::Pattern(_)
                    | TypeKind::Opaque
                    | TypeKind::Foreign(_) => None,
                };
                active_variant = None;
                let Some(next_ty) = next_ty else {
                    return false;
                };
                cur_ty = next_ty;
            }
            Proj::Index(_) => {
                active_variant = None;
                match desc.kind {
                    TypeKind::Slice(elem) if !is_byte_utf16_i64_or_str_elem(interns, elem) => {
                        saw_index = true;
                        cur_ty = elem;
                    }
                    TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Str
                    | TypeKind::Never
                    | TypeKind::Tuple(_)
                    | TypeKind::Array { .. }
                    | TypeKind::Slice(_)
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
                    | TypeKind::FnDef { .. }
                    | TypeKind::FnPtr { .. }
                    | TypeKind::Dynamic { .. }
                    | TypeKind::Closure { .. }
                    | TypeKind::CoroutineClosure { .. }
                    | TypeKind::Coroutine(_)
                    | TypeKind::Adt { .. }
                    | TypeKind::Pattern(_)
                    | TypeKind::Opaque
                    | TypeKind::Foreign(_) => return false,
                }
            }
            Proj::ConstantIndex { .. } | Proj::Subslice { .. } => return false,
        }
    }
    saw_index
}

/// Returns `true` iff `op` is a `VecIndex`/`VecIndexMut` call with a `usize` (`W32`) index into a
/// non-byte/u16/i64/str element type (e.g. `harm_buf[bin]` on `Vec<Complex<f64>>`).
fn is_safe_vec_index_call(func: &Func, interns: &Interns, op: &Op) -> bool {
    let OpKind::Call {
        semantic:
            CallSemantic::Standard(StandardOperation::VecIndex | StandardOperation::VecIndexMut),
        args,
        ..
    } = &op.kind
    else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    let types = &interns.types;
    let idx_ok = func.values.get(args[1]).is_some_and(|vd| {
        matches!(
            types.get(types.peeled(vd.ty)).map(|d| &d.kind),
            Some(TypeKind::Integer {
                width: IntWidth::W32,
                ..
            })
        )
    });
    if !idx_ok {
        return false;
    }
    op.result
        .and_then(|res| func.values.get(res))
        .is_some_and(|vd| {
            matches!(
                types.get(types.peeled(vd.ty)).map(|d| &d.kind),
                Some(TypeKind::Reference { pointee, .. })
                    if !is_byte_utf16_i64_or_str_elem(interns, *pointee)
            )
        })
}

/// Returns `true` iff `op` is `BinaryOp::Offset` or `Intrinsic::{offset, arith_offset}` on a
/// pointer whose pointee is NOT byte/u16/i64/str-sensitive (e.g., `*const Complex<f64>`).
fn is_safe_ptr_offset_op(func: &Func, interns: &Interns, op: &Op) -> bool {
    let ptr_ty = match &op.kind {
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            ty,
            ..
        } => func.values.get(*l).map_or(*ty, |vd| vd.ty),
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 2 && matches!(interns.str(*name), Some("offset" | "arith_offset")) =>
        {
            match func.values.get(args[0]) {
                Some(vd) => vd.ty,
                None => return false,
            }
        }
        OpKind::Binary { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Call { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => return false,
    };
    let types = &interns.types;
    matches!(
        types.get(types.peeled(ptr_ty)).map(|d| &d.kind),
        Some(TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. })
            if !is_byte_utf16_i64_or_str_elem(interns, *pointee)
    )
}

/// Peels transparent wrappers (including `NonNull<T>` / `TypeKind::Pattern(*const T)`) to a
/// reference or raw pointer, returning `(pointee, is_mut_ref)`.
fn unwrap_ptr_carrier_pointee(interns: &Interns, mut ty: TypeId) -> Option<(TypeId, bool)> {
    let types = &interns.types;
    for _ in 0..16 {
        let peeled = types.peeled(ty);
        let desc = types.get(peeled)?;
        match desc.kind {
            TypeKind::Pattern(inner) if inner != peeled => ty = inner,
            TypeKind::Reference { pointee, mutable } => return Some((pointee, mutable)),
            TypeKind::RawPointer { pointee, .. } => return Some((pointee, false)),
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Array { .. }
            | TypeKind::Slice(_)
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::Foreign(_) => return None,
        }
    }
    None
}

/// Unwraps one layer of `Slice(el)` / `Array { element: el, .. }` from a pointer pointee and
/// returns its peeled element `TypeId` iff it is NOT byte/u16/i64/str-sensitive.
fn ptr_pointee_safe_elem(interns: &Interns, pointee: TypeId) -> Option<TypeId> {
    let types = &interns.types;
    let pt = types.peeled(pointee);
    let elem = match types.get(pt).map(|d| &d.kind) {
        Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => types.peeled(*el),
        Some(
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Tuple(_)
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Closure { .. }
            | TypeKind::CoroutineClosure { .. }
            | TypeKind::Coroutine(_)
            | TypeKind::Adt { .. }
            | TypeKind::Pattern(_)
            | TypeKind::Opaque
            | TypeKind::Foreign(_),
        ) => pt,
        None => return None,
    };
    (!is_byte_utf16_i64_or_str_elem(interns, elem)).then_some(elem)
}

/// Returns `true` iff `CastKind::Transmute` from `from` to `to` is strictly a pointer-carrier
/// retype (e.g. `*const [usize]` <-> `NonNull<[usize]>` <-> `*mut [usize]` <-> `*mut usize` <->
/// `NonNull<usize>` <-> `&usize`) over the exact same non-byte/non-u16/non-i64/non-str element
/// type, never involving `&mut` or scalar bit reinterpretation (`f64 -> u64`, `*const u32 ->
/// *const [u8; 4]`, etc.).
fn is_safe_ptr_transmute(interns: &Interns, from: TypeId, to: TypeId) -> bool {
    let Some((fp, false)) = unwrap_ptr_carrier_pointee(interns, from) else {
        return false;
    };
    let Some((tp, false)) = unwrap_ptr_carrier_pointee(interns, to) else {
        return false;
    };
    let Some(fe) = ptr_pointee_safe_elem(interns, fp) else {
        return false;
    };
    let Some(te) = ptr_pointee_safe_elem(interns, tp) else {
        return false;
    };
    fe == te
}

/// Returns `true` iff `RawView` takes an immutable raw pointer (`mutable == false`, path `[]` or
/// `[Proj::Deref]`) from an immutable `&T` whose pointee element is NOT byte/u16/i64/str-sensitive
/// (e.g. `slice::as_ptr` on `&[usize]`). Any downstream sensitive `Deref`, write, or escape still
/// propagates `ptr_sens` back through `RawView`.
fn is_safe_immut_raw_view(
    func: &Func,
    interns: &Interns,
    root: Root,
    path: &[Proj],
    mutable: bool,
) -> bool {
    if mutable || !matches!(path, [] | [Proj::Deref]) {
        return false;
    }
    let Root::Value(v) = root else {
        return false;
    };
    let Some(vd) = func.values.get(v) else {
        return false;
    };
    let types = &interns.types;
    matches!(
        types.get(types.peeled(vd.ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if ptr_pointee_safe_elem(interns, *pointee).is_some()
    )
}

const REACT_ISLAND_DISPATCH_MARKER_PROP: &str = "__mires_dom_island_dispatch_v1";

/// Fail-closed superset of `opt::react_memo::scan_presence` checked in O(1) per op during
/// `StageFnDigests` hashing so non-React crates skip `b1_react_memo` completely.
fn op_has_react_memo_marker(func: &Func, op: &Op, interns: &Interns) -> bool {
    match &op.kind {
        OpKind::Call {
            semantic: CallSemantic::Host(payload),
            ..
        } => match payload {
            HostPayload::Marker { section, .. } => match interns.str(*section) {
                Some(sec) => matches!(
                    HostIntrinsic::from_section(sec),
                    Some(
                        HostIntrinsic::BoxNew
                            | HostIntrinsic::BoxVal
                            | HostIntrinsic::BoxRef
                            | HostIntrinsic::BoxMut
                            | HostIntrinsic::BoxTake
                            | HostIntrinsic::BoxDrop
                            | HostIntrinsic::BoxAlive
                            | HostIntrinsic::SlotSet
                            | HostIntrinsic::NoMemo
                    )
                ),
                None => true,
            },
            HostPayload::Extern(raw) => match interns.bytes(*raw) {
                Some(bytes) => match std::str::from_utf8(bytes) {
                    Ok(text) => {
                        text.contains("react")
                            || (func.params().len() == 3
                                && text.contains(REACT_ISLAND_DISPATCH_MARKER_PROP))
                    }
                    Err(_) => true,
                },
                None => true,
            },
            HostPayload::Block { .. } | HostPayload::Map { .. } => false,
        },
        OpKind::Host {
            payload: HostPayload::Marker { section, .. },
            ..
        } => match interns.str(*section) {
            Some(sec) => HostIntrinsic::from_section(sec) == Some(HostIntrinsic::NoMemo),
            None => true,
        },
        OpKind::Const(ConstTree::Str(sid)) if func.params().len() == 3 => interns
            .str(*sid)
            .is_none_or(|s| s == REACT_ISLAND_DISPATCH_MARKER_PROP),
        OpKind::Const(ConstTree::Reference(inner)) if func.params().len() == 3 => {
            match inner.as_ref() {
                ConstTree::Str(sid) => interns
                    .str(*sid)
                    .is_none_or(|s| s == REACT_ISLAND_DISPATCH_MARKER_PROP),
                ConstTree::Unit
                | ConstTree::Scalar { .. }
                | ConstTree::Aggregate(_)
                | ConstTree::Variant { .. }
                | ConstTree::Reference(_)
                | ConstTree::Slice(_)
                | ConstTree::Global { .. }
                | ConstTree::Address(_)
                | ConstTree::Dyn { .. }
                | ConstTree::SliceAddress { .. }
                | ConstTree::StaticField { .. }
                | ConstTree::StaticSlice { .. }
                | ConstTree::ConstSlot { .. } => false,
            }
        }
        OpKind::Call {
            semantic:
                CallSemantic::Ordinary
                | CallSemantic::Standard(_)
                | CallSemantic::RawParts
                | CallSemantic::GlobalAllocator,
            ..
        }
        | OpKind::Host {
            payload: HostPayload::Extern(_) | HostPayload::Block { .. } | HostPayload::Map { .. },
            ..
        }
        | OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StrEraseMode {
    None,
    NonMarker,
    ReactDisplay,
}

fn const_tree_has_erasable_str(tree: &ConstTree, interns: &Interns, react_only: bool) -> bool {
    match tree {
        ConstTree::Str(s) => interns.str(*s).is_some_and(|text| {
            if react_only {
                !is_react_reserved_key_str(text)
            } else {
                !is_marker_like_str(text)
            }
        }),
        ConstTree::Aggregate(elems)
        | ConstTree::Variant { fields: elems, .. }
        | ConstTree::Slice(elems)
        | ConstTree::ConstSlot {
            elements: elems, ..
        } => elems
            .iter()
            .any(|el| const_tree_has_erasable_str(el, interns, react_only)),
        ConstTree::Reference(inner) => const_tree_has_erasable_str(inner, interns, react_only),
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Global { .. }
        | ConstTree::Address(_)
        | ConstTree::Dyn { .. }
        | ConstTree::SliceAddress { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => false,
    }
}

fn hash_const_tree(
    hasher: &mut Hasher128,
    tree: &ConstTree,
    interns: &Interns,
    include_raw: bool,
    erase_mode: StrEraseMode,
    mut out_tys: Option<&mut Vec<TypeId>>,
) {
    match tree {
        ConstTree::Unit => hasher.write(&[0]),
        ConstTree::Scalar { bits, width } => {
            hasher.write(&[1]);
            hash_int_width(hasher, *width);
            hasher.write(&bits.to_le_bytes());
        }
        ConstTree::Str(s) => {
            hasher.write(&[2]);
            match erase_mode {
                StrEraseMode::NonMarker => {
                    if let Some(text) = interns.str(*s).filter(|t| !is_marker_like_str(t)) {
                        hasher.write(&[2, u8::from(text.is_empty()), u8::from(text.is_ascii())]);
                    } else {
                        hash_str_id(hasher, *s, interns, include_raw);
                    }
                }
                StrEraseMode::ReactDisplay => {
                    if let Some(text) = interns.str(*s).filter(|t| !is_react_reserved_key_str(t)) {
                        hasher.write(&[3, u8::from(text.is_ascii())]);
                    } else {
                        hash_str_id(hasher, *s, interns, include_raw);
                    }
                }
                StrEraseMode::None => hash_str_id(hasher, *s, interns, include_raw),
            }
        }
        ConstTree::Aggregate(elems) => {
            hasher.write(&[3]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for el in elems {
                hash_const_tree(
                    hasher,
                    el,
                    interns,
                    include_raw,
                    erase_mode,
                    out_tys.as_deref_mut(),
                );
            }
        }
        ConstTree::Variant { variant, fields } => {
            hasher.write(&[4]);
            hasher.write(&variant.as_u32().to_le_bytes());
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for el in fields {
                hash_const_tree(
                    hasher,
                    el,
                    interns,
                    include_raw,
                    erase_mode,
                    out_tys.as_deref_mut(),
                );
            }
        }
        ConstTree::Reference(inner) => {
            hasher.write(&[5]);
            hash_const_tree(hasher, inner, interns, include_raw, erase_mode, out_tys);
        }
        ConstTree::Slice(elems) => {
            hasher.write(&[6]);
            hasher.write(&(elems.len() as u64).to_le_bytes());
            for el in elems {
                hash_const_tree(
                    hasher,
                    el,
                    interns,
                    include_raw,
                    erase_mode,
                    out_tys.as_deref_mut(),
                );
            }
        }
        ConstTree::Global { target, offset } => {
            hasher.write(&[7]);
            match target {
                GlobalReference::Function(d) => {
                    hasher.write(&[0]);
                    hash_item_id(hasher, d.item);
                    hash_str_id(hasher, d.link_name, interns, include_raw);
                }
                GlobalReference::Static(s) => {
                    hasher.write(&[1]);
                    hash_def_id(hasher, s.definition);
                    hash_str_id(hasher, s.link_name, interns, include_raw);
                }
                GlobalReference::Type(ty) => {
                    hasher.write(&[2]);
                    hasher.write(&ty.0.to_le_bytes());
                    if let Some(tys) = out_tys {
                        tys.push(*ty);
                    }
                }
            }
            hasher.write(&offset.to_le_bytes());
        }
        ConstTree::Address(addr) => {
            hasher.write(&[8]);
            hasher.write(&addr.to_le_bytes());
        }
        ConstTree::Dyn {
            data,
            concrete,
            vtable,
        } => {
            hasher.write(&[9]);
            hash_const_tree(
                hasher,
                data,
                interns,
                include_raw,
                StrEraseMode::None,
                out_tys.as_deref_mut(),
            );
            hasher.write(&concrete.0.to_le_bytes());
            if let Some(tys) = out_tys {
                tys.push(*concrete);
            }
            hash_str_id(hasher, *vtable, interns, include_raw);
        }
        ConstTree::SliceAddress { address, length } => {
            hasher.write(&[10]);
            hasher.write(&address.to_le_bytes());
            hasher.write(&length.to_le_bytes());
        }
        ConstTree::StaticField { target, path } => {
            hasher.write(&[11]);
            hash_def_id(hasher, target.definition);
            hash_str_id(hasher, target.link_name, interns, include_raw);
            hash_static_path(
                hasher,
                1 + path.rest.len(),
                std::iter::once(&path.first).chain(path.rest.iter()),
                interns,
                include_raw,
            );
        }
        ConstTree::StaticSlice {
            target,
            path,
            start,
            length,
        } => {
            hasher.write(&[12]);
            hash_def_id(hasher, target.definition);
            hash_str_id(hasher, target.link_name, interns, include_raw);
            hash_static_path(hasher, path.len(), path.iter(), interns, include_raw);
            hasher.write(&start.to_le_bytes());
            hasher.write(&length.to_le_bytes());
        }
        ConstTree::ConstSlot { index, elements } => {
            hasher.write(&[13]);
            hasher.write(&index.to_le_bytes());
            hasher.write(&(elements.len() as u64).to_le_bytes());
            for el in elements {
                hash_const_tree(
                    hasher,
                    el,
                    interns,
                    include_raw,
                    erase_mode,
                    out_tys.as_deref_mut(),
                );
            }
        }
    }
}

fn hash_const_tree_raw_ids(raw: &mut Hasher128, tree: &ConstTree) {
    match tree {
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => {}
        ConstTree::Str(s) => raw.write(&s.0.to_le_bytes()),
        ConstTree::Aggregate(elems)
        | ConstTree::Variant { fields: elems, .. }
        | ConstTree::Slice(elems)
        | ConstTree::ConstSlot {
            elements: elems, ..
        } => {
            for el in elems {
                hash_const_tree_raw_ids(raw, el);
            }
        }
        ConstTree::Reference(inner) => hash_const_tree_raw_ids(raw, inner),
        ConstTree::Global { target, .. } => match target {
            GlobalReference::Function(d) => raw.write(&d.link_name.0.to_le_bytes()),
            GlobalReference::Static(s) => raw.write(&s.link_name.0.to_le_bytes()),
            GlobalReference::Type(_) => {}
        },
        ConstTree::Dyn { data, vtable, .. } => {
            hash_const_tree_raw_ids(raw, data);
            raw.write(&vtable.0.to_le_bytes());
        }
        ConstTree::StaticField { target, path } => {
            raw.write(&target.link_name.0.to_le_bytes());
            for step in std::iter::once(&path.first).chain(path.rest.iter()) {
                if let StaticStep::Field(s) = *step {
                    raw.write(&s.0.to_le_bytes());
                }
            }
        }
        ConstTree::StaticSlice { target, path, .. } => {
            raw.write(&target.link_name.0.to_le_bytes());
            for step in path {
                if let StaticStep::Field(s) = *step {
                    raw.write(&s.0.to_le_bytes());
                }
            }
        }
    }
}

fn hash_caller_location_raw_ids(raw: &mut Hasher128, loc: CallerLocation) {
    if let CallerLocation::Site(sf) = loc {
        raw.write(&sf.0.to_le_bytes());
    }
}

fn hash_host_payload_raw_ids(raw: &mut Hasher128, payload: &HostPayload) {
    match payload {
        HostPayload::Extern(id) | HostPayload::Block(id) => raw.write(&id.0.to_le_bytes()),
        HostPayload::Marker {
            section, helpers, ..
        } => {
            raw.write(&section.0.to_le_bytes());
            for &(k, h) in helpers {
                raw.write(&k.0.to_le_bytes());
                raw.write(&h.link_name.0.to_le_bytes());
            }
        }
        HostPayload::Map { marker } => raw.write(&marker.0.to_le_bytes()),
    }
}

fn hash_op_raw_ids(raw: &mut Hasher128, op: &Op) {
    raw.write(&op.origin.0.to_le_bytes());
    match &op.kind {
        OpKind::Const(tree) => hash_const_tree_raw_ids(raw, tree),
        OpKind::Call {
            callee,
            track_caller,
            semantic,
            ..
        } => {
            match *callee {
                RCallee::Direct { link_name, .. } => raw.write(&link_name.0.to_le_bytes()),
                RCallee::Foreign { symbol, .. } => raw.write(&symbol.0.to_le_bytes()),
                RCallee::Runtime { member, .. } => raw.write(&member.0.to_le_bytes()),
                RCallee::Indirect { .. } | RCallee::Virtual { .. } | RCallee::Nop => {}
            }
            hash_caller_location_raw_ids(raw, *track_caller);
            if let CallSemantic::Host(payload) = semantic {
                hash_host_payload_raw_ids(raw, payload);
            }
        }
        OpKind::Intrinsic {
            name,
            fallback,
            track_caller,
            ..
        } => {
            raw.write(&name.0.to_le_bytes());
            if let Some(dir) = fallback {
                raw.write(&dir.link_name.0.to_le_bytes());
            }
            hash_caller_location_raw_ids(raw, *track_caller);
        }
        OpKind::Host { payload, .. } => hash_host_payload_raw_ids(raw, payload),
        OpKind::Drop { glue, .. } => {
            if let DropGlue::Direct(dir) = *glue {
                raw.write(&dir.link_name.0.to_le_bytes());
            }
        }
        OpKind::Assert { track_caller, .. } => hash_caller_location_raw_ids(raw, *track_caller),
        OpKind::VtableEq { vtable, .. } => raw.write(&vtable.0.to_le_bytes()),
        OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::SliceView { .. }
        | OpKind::Deref(_)
        | OpKind::StoreThrough { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_) => {}
    }
}

fn hash_root_and_path(
    hasher: &mut Hasher128,
    root: Root,
    path: &[Proj],
    mut out_tys: Option<&mut Vec<TypeId>>,
) {
    match root {
        Root::Value(v) => {
            hasher.write(&[0]);
            hasher.write(&v.0.to_le_bytes());
        }
        Root::Cell(c) => {
            hasher.write(&[1]);
            hasher.write(&c.0.to_le_bytes());
        }
    }
    hasher.write(&(path.len() as u64).to_le_bytes());
    for proj in path {
        match *proj {
            Proj::Deref => hasher.write(&[0]),
            Proj::Field { field, ty } => {
                hasher.write(&[1]);
                hasher.write(&field.to_le_bytes());
                hasher.write(&ty.0.to_le_bytes());
                if let Some(tys) = out_tys.as_deref_mut() {
                    tys.push(ty);
                }
            }
            Proj::Index(v) => {
                hasher.write(&[2]);
                hasher.write(&v.0.to_le_bytes());
            }
            Proj::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => {
                hasher.write(&[3]);
                hasher.write(&offset.to_le_bytes());
                hasher.write(&min_length.to_le_bytes());
                hasher.write(&[u8::from(from_end)]);
            }
            Proj::Subslice { from, to, from_end } => {
                hasher.write(&[4]);
                hasher.write(&from.to_le_bytes());
                hasher.write(&to.to_le_bytes());
                hasher.write(&[u8::from(from_end)]);
            }
            Proj::Downcast { variant } => {
                hasher.write(&[5]);
                hasher.write(&variant.to_le_bytes());
            }
        }
    }
}

fn hash_block_target(hasher: &mut Hasher128, target: &BlockTarget) {
    hasher.write(&target.block.0.to_le_bytes());
    hasher.write(&(target.args.len() as u64).to_le_bytes());
    for v in &target.args {
        hasher.write(&v.0.to_le_bytes());
    }
}

fn hash_binary_op(hasher: &mut Hasher128, op: BinaryOp) {
    let tag = match op {
        BinaryOp::Add => 0u8,
        BinaryOp::AddUnchecked => 1,
        BinaryOp::AddWithOverflow => 2,
        BinaryOp::Sub => 3,
        BinaryOp::SubUnchecked => 4,
        BinaryOp::SubWithOverflow => 5,
        BinaryOp::Mul => 6,
        BinaryOp::MulUnchecked => 7,
        BinaryOp::MulWithOverflow => 8,
        BinaryOp::Div => 9,
        BinaryOp::Rem => 10,
        BinaryOp::BitXor => 11,
        BinaryOp::BitAnd => 12,
        BinaryOp::BitOr => 13,
        BinaryOp::Shl => 14,
        BinaryOp::ShlUnchecked => 15,
        BinaryOp::Shr => 16,
        BinaryOp::ShrUnchecked => 17,
        BinaryOp::Eq => 18,
        BinaryOp::Lt => 19,
        BinaryOp::Le => 20,
        BinaryOp::Ne => 21,
        BinaryOp::Ge => 22,
        BinaryOp::Gt => 23,
        BinaryOp::Cmp => 24,
        BinaryOp::Offset => 25,
    };
    hasher.write(&[tag]);
}

fn hash_unary_op(hasher: &mut Hasher128, op: UnaryOp) {
    let tag = match op {
        UnaryOp::Not => 0u8,
        UnaryOp::Neg => 1,
        UnaryOp::PtrMetadata => 2,
    };
    hasher.write(&[tag]);
}

fn hash_cast_kind(hasher: &mut Hasher128, kind: CastKind) {
    match kind {
        CastKind::PointerExposeProvenance => hasher.write(&[0]),
        CastKind::PointerWithExposedProvenance => hasher.write(&[1]),
        CastKind::PointerCoercion => hasher.write(&[2]),
        CastKind::IntToInt => hasher.write(&[3]),
        CastKind::FloatToInt => hasher.write(&[4]),
        CastKind::FloatToFloat => hasher.write(&[5]),
        CastKind::IntToFloat => hasher.write(&[6]),
        CastKind::PtrToPtr => hasher.write(&[7]),
        CastKind::FnPtrToPtr => hasher.write(&[8]),
        CastKind::Transmute => hasher.write(&[9]),
        CastKind::Subtype => hasher.write(&[10]),
        CastKind::DynUpcast { slot } => {
            hasher.write(&[11]);
            hash_opt_u32(hasher, slot);
        }
    }
}

fn hash_coroutine_kind(hasher: &mut Hasher128, k: CoroutineKind) {
    match k {
        CoroutineKind::Coroutine { movable } => hasher.write(&[0, u8::from(movable)]),
        CoroutineKind::Desugared { kind, source } => {
            let d = match kind {
                CoroutineDesugaring::Async => 0u8,
                CoroutineDesugaring::Gen => 1,
                CoroutineDesugaring::AsyncGen => 2,
            };
            let s = match source {
                CoroutineSource::Block => 0u8,
                CoroutineSource::Closure => 1,
                CoroutineSource::Function => 2,
            };
            hasher.write(&[1, d, s]);
        }
    }
}

fn hash_assert_msg(hasher: &mut Hasher128, msg: &AssertMessage<ValueId>) {
    match msg {
        AssertMessage::BoundsCheck { length, index } => {
            hasher.write(&[0]);
            hasher.write(&length.0.to_le_bytes());
            hasher.write(&index.0.to_le_bytes());
        }
        AssertMessage::Overflow { op, left, right } => {
            hasher.write(&[1]);
            hash_binary_op(hasher, *op);
            hasher.write(&left.0.to_le_bytes());
            hasher.write(&right.0.to_le_bytes());
        }
        AssertMessage::OverflowNeg(v) => {
            hasher.write(&[2]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::DivisionByZero(v) => {
            hasher.write(&[3]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::RemainderByZero(v) => {
            hasher.write(&[4]);
            hasher.write(&v.0.to_le_bytes());
        }
        AssertMessage::ResumedAfterReturn(k) => {
            hasher.write(&[5]);
            hash_coroutine_kind(hasher, *k);
        }
        AssertMessage::ResumedAfterPanic(k) => {
            hasher.write(&[6]);
            hash_coroutine_kind(hasher, *k);
        }
        AssertMessage::ResumedAfterDrop(k) => {
            hasher.write(&[7]);
            hash_coroutine_kind(hasher, *k);
        }
        AssertMessage::MisalignedPointer { required, found } => {
            hasher.write(&[8]);
            hasher.write(&required.0.to_le_bytes());
            hasher.write(&found.0.to_le_bytes());
        }
        AssertMessage::NullPointer => hasher.write(&[9]),
        AssertMessage::NullReference => hasher.write(&[10]),
        AssertMessage::InvalidEnum(v) => {
            hasher.write(&[11]);
            hasher.write(&v.0.to_le_bytes());
        }
    }
}

#[derive(Clone, Copy)]
struct LiteralSensitivity<'a> {
    scalar_sensitive: Option<&'a [bool]>,
    bitand_used: Option<&'a [bool]>,
    str_sensitive: &'a [bool],
    str_erase_mode: StrEraseMode,
}

struct DualBodyCtx<'a> {
    raw_extras: Option<&'a mut Hasher128>,
    root_tys: &'a mut Vec<TypeId>,
    has_erasable_non_react: bool,
    has_erasable_react_str: bool,
    has_react_memo_marker: bool,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "exhaustive match over every OpKind variant under deny(wildcard_enum_match_arm)"
)]
fn hash_op(
    hasher: &mut Hasher128,
    op: &Op,
    func: &Func,
    interns: &Interns,
    include_raw: bool,
    hash_origins: bool,
    equiv: Option<LiteralSensitivity<'_>>,
    mut dual: Option<&mut DualBodyCtx<'_>>,
) {
    hash_opt_u32(hasher, op.result.map(|v| v.0));
    if hash_origins {
        hasher.write(&op.origin.0.to_le_bytes());
    }
    if let Some(ctx) = dual.as_deref_mut() {
        if let Some(raw) = ctx.raw_extras.as_deref_mut() {
            hash_op_raw_ids(raw, op);
        }
        if !ctx.has_react_memo_marker && op_has_react_memo_marker(func, op, interns) {
            ctx.has_react_memo_marker = true;
        }
    }
    match &op.kind {
        OpKind::Const(tree) => {
            hasher.write(&[0]);
            let mut out_tys = None;
            if let Some(ctx) = dual {
                if !ctx.has_erasable_non_react {
                    let scalar_erasable = if let ConstTree::Scalar { bits, width } = tree {
                        op.result.is_some_and(|r| {
                            func.values.get(r).is_some_and(|vd| {
                                is_erasable_prim_scalar(interns, vd.ty, *bits, *width, false)
                            })
                        })
                    } else {
                        false
                    };
                    if scalar_erasable || const_tree_has_erasable_str(tree, interns, false) {
                        ctx.has_erasable_non_react = true;
                    }
                }
                if !ctx.has_erasable_react_str && const_tree_has_erasable_str(tree, interns, true) {
                    ctx.has_erasable_react_str = true;
                }
                out_tys = Some(&mut *ctx.root_tys);
            }
            if let (Some(sens), Some(res)) = (equiv, op.result) {
                let r_idx = res.0 as usize;
                let str_sens = sens.str_sensitive.get(r_idx).copied().unwrap_or(true);
                if let (Some(sc_slice), ConstTree::Scalar { bits, width }) =
                    (sens.scalar_sensitive, tree)
                {
                    let scalar_sens = sc_slice.get(r_idx).copied().unwrap_or(true);
                    let is_bitand = sens
                        .bitand_used
                        .and_then(|ba| ba.get(r_idx).copied())
                        .unwrap_or(false);
                    let erasable = func.values.get(res).is_some_and(|vd| {
                        is_erasable_prim_scalar(interns, vd.ty, *bits, *width, is_bitand)
                    });
                    if !scalar_sens && erasable {
                        hasher.write(&[250]);
                        hash_int_width(hasher, *width);
                        return;
                    }
                }
                let erase_mode = if str_sens {
                    StrEraseMode::None
                } else {
                    sens.str_erase_mode
                };
                hash_const_tree(hasher, tree, interns, include_raw, erase_mode, out_tys);
            } else {
                hash_const_tree(
                    hasher,
                    tree,
                    interns,
                    include_raw,
                    StrEraseMode::None,
                    out_tys,
                );
            }
        }
        OpKind::Copy(v) => {
            hasher.write(&[1]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Move(v) => {
            hasher.write(&[2]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Aggregate {
            ty,
            variant,
            active_field,
            fields,
        } => {
            hasher.write(&[3]);
            hasher.write(&ty.0.to_le_bytes());
            if let Some(ctx) = dual {
                ctx.root_tys.push(*ty);
            }
            hasher.write(&variant.to_le_bytes());
            hash_opt_u32(hasher, *active_field);
            hasher.write(&(fields.len() as u64).to_le_bytes());
            for f in fields {
                hasher.write(&f.0.to_le_bytes());
            }
        }
        OpKind::Repeat { v, count } => {
            hasher.write(&[4]);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&count.to_le_bytes());
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            hasher.write(&[5]);
            hasher.write(&base.0.to_le_bytes());
            hash_opt_u32(hasher, *variant);
            hasher.write(&field.to_le_bytes());
        }
        OpKind::SetField {
            base,
            variant,
            field,
            v,
        } => {
            hasher.write(&[6]);
            hasher.write(&base.0.to_le_bytes());
            hash_opt_u32(hasher, *variant);
            hasher.write(&field.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Discriminant(v) => {
            hasher.write(&[7]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::SetDiscriminant { base, variant } => {
            hasher.write(&[8]);
            hasher.write(&base.0.to_le_bytes());
            hasher.write(&variant.to_le_bytes());
        }
        OpKind::CellAlloc(c) => {
            hasher.write(&[9]);
            hasher.write(&c.0.to_le_bytes());
        }
        OpKind::CellLoad(c) => {
            hasher.write(&[10]);
            hasher.write(&c.0.to_le_bytes());
        }
        OpKind::CellStore { cell, v } => {
            hasher.write(&[11]);
            hasher.write(&cell.0.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => {
            hasher.write(&[12, u8::from(*mutable)]);
            hash_root_and_path(hasher, *root, path, dual.map(|c| &mut *c.root_tys));
        }
        OpKind::RawView {
            root,
            path,
            mutable,
        } => {
            hasher.write(&[13, u8::from(*mutable)]);
            hash_root_and_path(hasher, *root, path, dual.map(|c| &mut *c.root_tys));
        }
        OpKind::SliceView { ptr, len } => {
            hasher.write(&[14]);
            hasher.write(&ptr.0.to_le_bytes());
            hasher.write(&len.0.to_le_bytes());
        }
        OpKind::Deref(v) => {
            hasher.write(&[15]);
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::StoreThrough { ptr, v } => {
            hasher.write(&[16]);
            hasher.write(&ptr.0.to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::Binary { op, l, r, ty } => {
            hasher.write(&[17]);
            hash_binary_op(hasher, *op);
            hasher.write(&l.0.to_le_bytes());
            hasher.write(&r.0.to_le_bytes());
            hasher.write(&ty.0.to_le_bytes());
            if let Some(ctx) = dual {
                ctx.root_tys.push(*ty);
            }
        }
        OpKind::Unary { op, v, ty } => {
            hasher.write(&[18]);
            hash_unary_op(hasher, *op);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&ty.0.to_le_bytes());
            if let Some(ctx) = dual {
                ctx.root_tys.push(*ty);
            }
        }
        OpKind::Cast { kind, v, from, to } => {
            hasher.write(&[19]);
            hash_cast_kind(hasher, *kind);
            hasher.write(&v.0.to_le_bytes());
            hasher.write(&from.0.to_le_bytes());
            hasher.write(&to.0.to_le_bytes());
            if let Some(ctx) = dual {
                ctx.root_tys.push(*from);
                ctx.root_tys.push(*to);
            }
        }
        OpKind::Call {
            callee,
            args,
            track_caller,
            semantic,
        } => {
            hasher.write(&[20]);
            match *callee {
                RCallee::Direct { item, link_name } => {
                    hasher.write(&[0]);
                    hash_item_id(hasher, item);
                    hash_str_id(hasher, link_name, interns, include_raw);
                }
                RCallee::Foreign { definition, symbol } => {
                    hasher.write(&[1]);
                    hash_def_id(hasher, definition);
                    hash_str_id(hasher, symbol, interns, include_raw);
                }
                RCallee::Indirect {
                    function,
                    signature,
                } => {
                    hasher.write(&[2]);
                    hasher.write(&function.0.to_le_bytes());
                    hasher.write(&signature.0.to_le_bytes());
                    if let Some(ctx) = dual {
                        ctx.root_tys.push(signature);
                    }
                }
                RCallee::Virtual { slot, receiver } => {
                    hasher.write(&[3]);
                    hasher.write(&slot.to_le_bytes());
                    hasher.write(&receiver.0.to_le_bytes());
                    if let Some(ctx) = dual {
                        ctx.root_tys.push(receiver);
                    }
                }
                RCallee::Runtime { member, sysroot } => {
                    hasher.write(&[4, u8::from(sysroot)]);
                    hash_str_id(hasher, member, interns, include_raw);
                }
                RCallee::Nop => hasher.write(&[5]),
            }
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                hasher.write(&a.0.to_le_bytes());
            }
            hash_caller_location(hasher, *track_caller, interns, include_raw);
            match semantic {
                CallSemantic::Ordinary => hasher.write(&[0]),
                CallSemantic::Standard(sop) => {
                    hasher.write(&[1]);
                    hash_std(hasher, sop);
                }
                CallSemantic::Host(payload) => {
                    hasher.write(&[2]);
                    hash_host_payload(hasher, payload, interns, include_raw);
                }
                CallSemantic::RawParts => hasher.write(&[3]),
                CallSemantic::GlobalAllocator => hasher.write(&[4]),
            }
        }
        OpKind::Intrinsic {
            name,
            types,
            fallback,
            args,
            track_caller,
        } => {
            hasher.write(&[21]);
            hash_str_id(hasher, *name, interns, include_raw);
            hasher.write(&(types.len() as u64).to_le_bytes());
            for &ty in types {
                hasher.write(&ty.0.to_le_bytes());
                if let Some(ctx) = dual.as_deref_mut() {
                    ctx.root_tys.push(ty);
                }
            }
            match fallback {
                Some(dir) => {
                    hasher.write(&[1]);
                    hash_item_id(hasher, dir.item);
                    hash_str_id(hasher, dir.link_name, interns, include_raw);
                }
                None => hasher.write(&[0]),
            }
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                hasher.write(&a.0.to_le_bytes());
            }
            hash_caller_location(hasher, *track_caller, interns, include_raw);
        }
        OpKind::Host { payload, args } => {
            hasher.write(&[22]);
            hash_host_payload(hasher, payload, interns, include_raw);
            hasher.write(&(args.len() as u64).to_le_bytes());
            for a in args {
                hasher.write(&a.0.to_le_bytes());
            }
        }
        OpKind::Drop { root, path, glue } => {
            hasher.write(&[23]);
            hash_root_and_path(hasher, *root, path, dual.map(|c| &mut *c.root_tys));
            match *glue {
                DropGlue::None => hasher.write(&[0]),
                DropGlue::Direct(dir) => {
                    hasher.write(&[1]);
                    hash_item_id(hasher, dir.item);
                    hash_str_id(hasher, dir.link_name, interns, include_raw);
                }
                DropGlue::Dynamic => hasher.write(&[2]),
            }
        }
        OpKind::Assert {
            cond,
            expected,
            msg,
            track_caller,
        } => {
            hasher.write(&[24, u8::from(*expected)]);
            hasher.write(&cond.0.to_le_bytes());
            hash_assert_msg(hasher, msg);
            hash_caller_location(hasher, *track_caller, interns, include_raw);
        }
        OpKind::SpillRead(slot) => {
            hasher.write(&[25]);
            hasher.write(&slot.get().to_le_bytes());
        }
        OpKind::SpillWrite { index, v } => {
            hasher.write(&[26]);
            hasher.write(&index.get().to_le_bytes());
            hasher.write(&v.0.to_le_bytes());
        }
        OpKind::NativeMap(op) => {
            hasher.write(&[27]);
            hash_std(hasher, op.as_ref());
            if let Some(ctx) = dual {
                ctx.root_tys.push(op.meta.map_ty);
                ctx.root_tys.push(op.meta.key_ty);
                if let Some(vty) = op.meta.val_ty() {
                    ctx.root_tys.push(vty);
                }
            }
        }
        OpKind::VtableEq { fat, vtable } => {
            hasher.write(&[28]);
            hasher.write(&fat.0.to_le_bytes());
            hash_str_id(hasher, *vtable, interns, include_raw);
        }
        OpKind::NativeRc(op) => {
            hasher.write(&[29]);
            hash_std(hasher, op.as_ref());
            if let Some(ctx) = dual {
                op.for_each_type(|ty| ctx.root_tys.push(ty));
            }
        }
        OpKind::NativeVec(op) => {
            hasher.write(&[30]);
            hash_std(hasher, op.as_ref());
            if let Some(ctx) = dual {
                op.for_each_type(|ty| ctx.root_tys.push(ty));
            }
        }
        OpKind::SoaVec(op) => {
            hasher.write(&[31]);
            hash_std(hasher, op.as_ref());
            if let Some(ctx) = dual {
                op.for_each_type(|ty| ctx.root_tys.push(ty));
            }
        }
    }
}

fn hash_func_body(
    hasher: &mut Hasher128,
    func: &Func,
    interns: &Interns,
    include_raw: bool,
    hash_origins: bool,
    equiv: Option<LiteralSensitivity<'_>>,
    mut dual: Option<&mut DualBodyCtx<'_>>,
) {
    hash_item_id(hasher, func.item);
    hash_signature(hasher, &func.sig);
    if let Some(ctx) = dual.as_deref_mut() {
        ctx.root_tys.extend(func.sig.arguments.iter().copied());
        ctx.root_tys.push(func.sig.result);
    }
    hasher.write(&(func.values.len() as u64).to_le_bytes());
    for vdef in &func.values {
        hasher.write(&vdef.ty.0.to_le_bytes());
        hasher.write(&[vdef.carrier as u8]);
        if hash_origins {
            hasher.write(&vdef.origin.0.to_le_bytes());
        }
        if let Some(ctx) = dual.as_deref_mut() {
            ctx.root_tys.push(vdef.ty);
            if let Some(raw) = ctx.raw_extras.as_deref_mut() {
                raw.write(&vdef.origin.0.to_le_bytes());
            }
        }
    }
    hasher.write(&(func.cells.len() as u64).to_le_bytes());
    for cdef in &func.cells {
        hasher.write(&cdef.ty.0.to_le_bytes());
        hasher.write(&[u8::from(cdef.boxed), u8::from(cdef.preserve_identity)]);
        if hash_origins {
            hasher.write(&cdef.origin.0.to_le_bytes());
        }
        if let Some(ctx) = dual.as_deref_mut() {
            ctx.root_tys.push(cdef.ty);
            if let Some(raw) = ctx.raw_extras.as_deref_mut() {
                raw.write(&cdef.origin.0.to_le_bytes());
            }
        }
    }
    hasher.write(&(func.blocks.len() as u64).to_le_bytes());
    for block in &func.blocks {
        hasher.write(&(block.params.len() as u64).to_le_bytes());
        for p in &block.params {
            hasher.write(&p.0.to_le_bytes());
        }
        hasher.write(&(block.plain_ops.len() as u64).to_le_bytes());
        for op in &block.plain_ops {
            hash_op(
                hasher,
                op,
                func,
                interns,
                include_raw,
                hash_origins,
                equiv,
                dual.as_deref_mut(),
            );
        }
        match &block.term {
            RTerm::Goto(t) => {
                hasher.write(&[0]);
                hash_block_target(hasher, t);
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => {
                hasher.write(&[1]);
                hasher.write(&scrut.0.to_le_bytes());
                hasher.write(&scrut_ty.0.to_le_bytes());
                if let Some(ctx) = dual.as_deref_mut() {
                    ctx.root_tys.push(*scrut_ty);
                }
                hasher.write(&(cases.len() as u64).to_le_bytes());
                for c in cases {
                    hasher.write(&c.value.to_le_bytes());
                    hash_block_target(hasher, &c.target);
                }
                hash_block_target(hasher, default);
            }
            RTerm::Return(val) => {
                hasher.write(&[2]);
                hash_opt_u32(hasher, val.map(|v| v.0));
            }
            RTerm::Throw(val) => {
                hasher.write(&[3]);
                hash_opt_u32(hasher, val.map(|v| v.0));
            }
            RTerm::Unreachable => hasher.write(&[4]),
            RTerm::Invoke { op, normal, unwind } => {
                hasher.write(&[5]);
                hash_op(
                    hasher,
                    op.as_op(),
                    func,
                    interns,
                    include_raw,
                    hash_origins,
                    equiv,
                    dual.as_deref_mut(),
                );
                hash_block_target(hasher, normal);
                hash_block_target(hasher, unwind);
            }
        }
    }
}

struct ComputedFnDigests {
    exact: Hash128,
    raw: Option<Hash128>,
    local_raw: Option<Hash128>,
    fn_types: Hash128,
    has_erasable_non_react: bool,
    has_erasable_react_str: bool,
    has_react_memo_marker: bool,
}

fn hash_item_origins_canonical(hasher: &mut Hasher128, item: &LinkItem, interns: &Interns) {
    if let Some(origins) = item.jir.origins() {
        hasher.write(&[1]);
        hasher.write(&ThinSummary::compute_origin_full_hash(Some(origins), interns).to_bytes());
    } else if let Some(thin) =
        item.jir.summary().and_then(|s| s.thin()).filter(|t| {
            t.has_canonical_hashes() && t.flags.contains(ThinFlags::MAY_READ_ORIGIN_SPANS)
        })
    {
        hasher.write(&[1]);
        hasher.write(&thin.origin_full_hash.to_bytes());
    } else {
        hasher.write(&[0]);
    }
}

/// Computes canonical `exact`, optional `raw_id` + `local_raw_id`, per-function reachable
/// `fn_types_digest`, and erasable-constant presence flags in ONE single pass over `func`.
fn compute_fn_exact_and_raw(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    prehashed: &PrehashedInterns,
    need_raw: bool,
    scratch: &mut TypeWalkScratch,
) -> ComputedFnDigests {
    let mut exact_h = Hasher128::new();
    exact_h.write(b"mires.post_o_cache.fn_exact.v2\0");
    exact_h.write(&exe_fingerprint().to_bytes());
    hash_item_metadata(&mut exact_h, name, item);

    scratch.roots.clear();
    if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
        scratch.roots.push(ty);
    }

    let mut raw_extras_storage = Hasher128::new();
    let (has_erasable_non_react, has_erasable_react_str, has_react_memo_marker) = {
        let mut dual = DualBodyCtx {
            raw_extras: need_raw.then_some(&mut raw_extras_storage),
            root_tys: &mut scratch.roots,
            has_erasable_non_react: false,
            has_erasable_react_str: false,
            has_react_memo_marker: false,
        };
        hash_func_body(
            &mut exact_h,
            func,
            interns,
            false,
            false,
            None,
            Some(&mut dual),
        );
        (
            dual.has_erasable_non_react,
            dual.has_erasable_react_str,
            dual.has_react_memo_marker,
        )
    };

    // Move `roots` out temporarily to satisfy disjoint borrow with `scratch`.
    let roots = std::mem::take(&mut scratch.roots);
    let fn_types = prehashed.closure_digest(&roots, interns, scratch);
    scratch.roots = roots;

    exact_h.write(&fn_types.to_bytes());
    let exact = exact_h.finish();

    let (raw, local_raw) = if need_raw {
        let mut local_h = Hasher128::new();
        local_h.write(b"mires.post_o_cache.fn_local_raw.v2\0");
        local_h.write(&exe_fingerprint().to_bytes());
        local_h.write(&exact.to_bytes());
        hash_item_origins_canonical(&mut local_h, item, interns);
        local_h.write(&raw_extras_storage.finish().to_bytes());
        let local_raw = local_h.finish();
        let raw = combine_hash(
            b"mires.post_o_cache.fn_raw.v3\0",
            local_raw,
            prehashed.raw_ins,
        );
        (Some(raw), Some(local_raw))
    } else {
        (None, None)
    };
    ComputedFnDigests {
        exact,
        raw,
        local_raw,
        fn_types,
        has_erasable_non_react,
        has_erasable_react_str,
        has_react_memo_marker,
    }
}

#[derive(Clone, Copy)]
enum RawHashMode {
    None,
    LocalOnly,
    Full(Option<Hash128>),
}

/// Single-function variant of [`compute_fn_exact_and_raw`] producing bit-identical digests without
/// building a full [`PrehashedInterns`] (used by `compute_react_fn_override`,
/// `compute_raw_for_fn`, and incremental `add_or_update_items`).
fn compute_fn_exact_and_raw_single(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    need_raw: bool,
) -> ComputedFnDigests {
    compute_fn_exact_and_raw_single_with_mode(
        name,
        item,
        func,
        interns,
        if need_raw {
            RawHashMode::Full(None)
        } else {
            RawHashMode::None
        },
    )
}

fn compute_fn_exact_and_raw_single_with_raw_ins(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    need_raw: bool,
    known_raw_ins: Option<Hash128>,
) -> ComputedFnDigests {
    compute_fn_exact_and_raw_single_with_mode(
        name,
        item,
        func,
        interns,
        if need_raw {
            RawHashMode::Full(known_raw_ins)
        } else {
            RawHashMode::None
        },
    )
}

fn compute_fn_exact_and_raw_single_with_mode(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    raw_mode: RawHashMode,
) -> ComputedFnDigests {
    let want_local = !matches!(raw_mode, RawHashMode::None);
    let mut exact_h = Hasher128::new();
    exact_h.write(b"mires.post_o_cache.fn_exact.v2\0");
    exact_h.write(&exe_fingerprint().to_bytes());
    hash_item_metadata(&mut exact_h, name, item);

    let mut roots =
        Vec::with_capacity(func.sig.arguments.len() + func.values.len() + func.cells.len() + 4);
    if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
        roots.push(ty);
    }

    let mut raw_extras_storage = Hasher128::new();
    let (has_erasable_non_react, has_erasable_react_str, has_react_memo_marker) = {
        let mut dual = DualBodyCtx {
            raw_extras: want_local.then_some(&mut raw_extras_storage),
            root_tys: &mut roots,
            has_erasable_non_react: false,
            has_erasable_react_str: false,
            has_react_memo_marker: false,
        };
        hash_func_body(
            &mut exact_h,
            func,
            interns,
            false,
            false,
            None,
            Some(&mut dual),
        );
        (
            dual.has_erasable_non_react,
            dual.has_erasable_react_str,
            dual.has_react_memo_marker,
        )
    };

    let fn_types = compute_single_closure_digest(&roots, interns);
    exact_h.write(&fn_types.to_bytes());
    let exact = exact_h.finish();

    let (raw, local_raw) = match raw_mode {
        RawHashMode::None => (None, None),
        RawHashMode::LocalOnly => {
            let mut local_h = Hasher128::new();
            local_h.write(b"mires.post_o_cache.fn_local_raw.v2\0");
            local_h.write(&exe_fingerprint().to_bytes());
            local_h.write(&exact.to_bytes());
            hash_item_origins_canonical(&mut local_h, item, interns);
            local_h.write(&raw_extras_storage.finish().to_bytes());
            (None, Some(local_h.finish()))
        }
        RawHashMode::Full(known_raw_ins) => {
            let mut local_h = Hasher128::new();
            local_h.write(b"mires.post_o_cache.fn_local_raw.v2\0");
            local_h.write(&exe_fingerprint().to_bytes());
            local_h.write(&exact.to_bytes());
            hash_item_origins_canonical(&mut local_h, item, interns);
            local_h.write(&raw_extras_storage.finish().to_bytes());
            let local_raw = local_h.finish();
            let raw_ins = known_raw_ins.unwrap_or_else(|| hash_interns_raw_only(interns));
            let raw = combine_hash(b"mires.post_o_cache.fn_raw.v3\0", local_raw, raw_ins);
            (Some(raw), Some(local_raw))
        }
    };
    ComputedFnDigests {
        exact,
        raw,
        local_raw,
        fn_types,
        has_erasable_non_react,
        has_erasable_react_str,
        has_react_memo_marker,
    }
}

#[cfg(test)]
fn compute_fn_digest(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    _interns_digest: Hash128,
    include_raw: bool,
) -> Hash128 {
    let d = compute_fn_exact_and_raw_single(name, item, func, interns, include_raw);
    if include_raw {
        d.raw.expect("include_raw is true")
    } else {
        d.exact
    }
}

struct BackwardDepGraph {
    val_deps: Vec<Vec<ValueId>>,
    val_deps_scalar: Vec<Vec<ValueId>>,
    val_deref_src: Vec<Option<ValueId>>,
    val_def_cell: Vec<Option<CellId>>,
    val_load_cell: Vec<Option<CellId>>,
    val_addr_cell: Vec<Option<CellId>>,
    val_addr_val: Vec<Option<ValueId>>,
    val_ptr_parents: Vec<Vec<ValueId>>,
    val_def_is_fresh_alloc: Vec<bool>,
    cell_stores: Vec<Vec<ValueId>>,
    mut_addr_taken_cells: Vec<bool>,
    escaped_cells: Vec<bool>,
    escaped_allocs: Vec<bool>,
    escaped_ptr_vals: Vec<bool>,
    store_throughs: Vec<(ValueId, ValueId)>,
    deref_results: Vec<ValueId>,
}

fn is_safe_result_std_call(
    func: &Func,
    interns: &Interns,
    op: &Op,
    callee: &RCallee,
    args: &[ValueId],
    semantic: &CallSemantic,
) -> bool {
    let has_non_zst_result = op.result.is_some_and(|res| {
        func.values.get(res).is_some_and(|vd| {
            interns
                .types
                .get(interns.types.peeled(vd.ty))
                .is_some_and(|d| !d.layout.is_zst())
        })
    });
    if !has_non_zst_result || !matches!(callee, RCallee::Direct { .. }) {
        return false;
    }
    let is_std_or_box_new = matches!(semantic, CallSemantic::Standard(_))
        || matches!(
            call_host_intrinsic(op, interns),
            Some(HostIntrinsic::BoxNew)
        );
    if !is_std_or_box_new {
        return false;
    }
    // Fail closed if any argument is a mutable reference (e.g. `Vec::push(&mut v, alloc_ptr)`),
    // which can store a fresh-alloc pointer into an external container without returning it.
    !args.iter().any(|&a| {
        func.values.get(a).is_some_and(|vd| {
            matches!(
                interns
                    .types
                    .get(interns.types.peeled(vd.ty))
                    .map(|d| &d.kind),
                Some(TypeKind::Reference { mutable: true, .. })
            )
        })
    })
}

impl BackwardDepGraph {
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass SSA backward dependency, pointer-origin, and memory-escape graph builder"
    )]
    fn build(func: &Func, interns: &Interns) -> Self {
        let n_vals = func.values.len();
        let n_cells = func.cells.len();
        let mut val_deps: Vec<Vec<ValueId>> = vec![Vec::new(); n_vals];
        let mut val_deps_scalar: Vec<Vec<ValueId>> = vec![Vec::new(); n_vals];
        let mut val_deref_src: Vec<Option<ValueId>> = vec![None; n_vals];
        let mut val_def_cell: Vec<Option<CellId>> = vec![None; n_vals];
        let mut val_load_cell: Vec<Option<CellId>> = vec![None; n_vals];
        let mut val_addr_cell: Vec<Option<CellId>> = vec![None; n_vals];
        let mut val_addr_val: Vec<Option<ValueId>> = vec![None; n_vals];
        let mut val_ptr_parents: Vec<Vec<ValueId>> = vec![Vec::new(); n_vals];
        let mut val_def_is_fresh_alloc: Vec<bool> = vec![false; n_vals];
        let mut val_is_const: Vec<bool> = vec![false; n_vals];
        let mut cell_stores: Vec<Vec<ValueId>> = vec![Vec::new(); n_cells];
        let mut mut_addr_taken_cells: Vec<bool> = vec![false; n_cells];
        let mut store_throughs: Vec<(ValueId, ValueId)> = Vec::new();
        let mut deref_results: Vec<ValueId> = Vec::new();

        for block in &func.blocks {
            for op in block.all_ops() {
                if let Some(res) = op.result {
                    let ri = res.0 as usize;
                    if let Some(deps) = val_deps.get_mut(ri) {
                        op.kind.for_each_use(|u| deps.push(u));
                    }
                    if let Some(sdeps) = val_deps_scalar.get_mut(ri) {
                        match &op.kind {
                            OpKind::Deref(p) => {
                                if let Some(slot) = val_deref_src.get_mut(ri) {
                                    *slot = Some(*p);
                                }
                            }
                            OpKind::BorrowView { root, path, .. }
                                if is_safe_slice_index_borrow(func, interns, *root, path) =>
                            {
                                if let Root::Value(v) = *root {
                                    sdeps.push(v);
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(v),
                                path,
                                mutable: false,
                            } if !path.iter().any(|p| matches!(p, Proj::Index(_))) => {
                                if let Some(slot) = val_addr_val.get_mut(ri) {
                                    *slot = Some(*v);
                                }
                            }
                            OpKind::Call { callee, args, .. }
                                if is_safe_vec_index_call(func, interns, op) =>
                            {
                                callee.for_each_use(|u| sdeps.push(u));
                                if let Some(&vec_ref) = args.first() {
                                    sdeps.push(vec_ref);
                                }
                            }
                            OpKind::Binary {
                                op: BinaryOp::Offset,
                                l,
                                ..
                            } if is_safe_ptr_offset_op(func, interns, op) => {
                                sdeps.push(*l);
                            }
                            OpKind::Intrinsic { args, .. }
                                if is_safe_ptr_offset_op(func, interns, op) =>
                            {
                                if let Some(&base_ptr) = args.first() {
                                    sdeps.push(base_ptr);
                                }
                            }
                            OpKind::Call {
                                callee: RCallee::Direct { .. },
                                args,
                                semantic: CallSemantic::Ordinary,
                                ..
                            } => {
                                for &a in args {
                                    if !func.values.get(a).is_some_and(|vd| {
                                        is_safe_ordinary_prim_ref_arg(interns, vd.ty)
                                    }) {
                                        sdeps.push(a);
                                    }
                                }
                            }
                            OpKind::Const(_)
                            | OpKind::Copy(_)
                            | OpKind::Move(_)
                            | OpKind::Aggregate { .. }
                            | OpKind::Repeat { .. }
                            | OpKind::Field { .. }
                            | OpKind::SetField { .. }
                            | OpKind::Discriminant(_)
                            | OpKind::SetDiscriminant { .. }
                            | OpKind::CellAlloc(_)
                            | OpKind::CellLoad(_)
                            | OpKind::CellStore { .. }
                            | OpKind::BorrowView { .. }
                            | OpKind::RawView { .. }
                            | OpKind::SliceView { .. }
                            | OpKind::StoreThrough { .. }
                            | OpKind::Binary { .. }
                            | OpKind::Unary { .. }
                            | OpKind::Cast { .. }
                            | OpKind::Call { .. }
                            | OpKind::Intrinsic { .. }
                            | OpKind::Host { .. }
                            | OpKind::Drop { .. }
                            | OpKind::Assert { .. }
                            | OpKind::SpillRead(_)
                            | OpKind::SpillWrite { .. }
                            | OpKind::NativeMap(_)
                            | OpKind::NativeRc(_)
                            | OpKind::NativeVec(_)
                            | OpKind::SoaVec(_)
                            | OpKind::VtableEq { .. } => {
                                op.kind.for_each_use(|u| sdeps.push(u));
                            }
                        }
                    }
                    match &op.kind {
                        OpKind::CellLoad(cell) => {
                            if let Some(slot) = val_def_cell.get_mut(ri) {
                                *slot = Some(*cell);
                            }
                            if let Some(slot) = val_load_cell.get_mut(ri) {
                                *slot = Some(*cell);
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(cell),
                            ..
                        } => {
                            if let Some(slot) = val_def_cell.get_mut(ri) {
                                *slot = Some(*cell);
                            }
                            if let Some(slot) = val_addr_cell.get_mut(ri) {
                                *slot = Some(*cell);
                            }
                        }
                        OpKind::Copy(s)
                        | OpKind::Move(s)
                        | OpKind::Cast { v: s, .. }
                        | OpKind::BorrowView {
                            root: Root::Value(s),
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(s),
                            ..
                        }
                        | OpKind::SliceView { ptr: s, .. }
                        | OpKind::Field { base: s, .. }
                        | OpKind::Repeat { v: s, .. }
                        | OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: s,
                            ..
                        } => {
                            if let Some(parents) = val_ptr_parents.get_mut(ri) {
                                parents.push(*s);
                            }
                        }
                        OpKind::Aggregate { fields, .. } => {
                            if let Some(parents) = val_ptr_parents.get_mut(ri) {
                                parents.extend(fields.iter().copied());
                            }
                        }
                        OpKind::Intrinsic { name, args, .. } => {
                            if let Some(parents) = val_ptr_parents.get_mut(ri) {
                                if matches!(interns.str(*name), Some("offset" | "arith_offset")) {
                                    if let Some(&base) = args.first() {
                                        parents.push(base);
                                    }
                                } else {
                                    parents.extend(args.iter().copied());
                                }
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if matches!(semantic, CallSemantic::GlobalAllocator) {
                                if let Some(slot) = val_def_is_fresh_alloc.get_mut(ri) {
                                    *slot = true;
                                }
                            } else if is_safe_result_std_call(
                                func, interns, op, callee, args, semantic,
                            ) {
                                if let Some(parents) = val_ptr_parents.get_mut(ri) {
                                    parents.extend(args.iter().copied());
                                }
                            }
                        }
                        OpKind::Deref(_) => deref_results.push(res),
                        OpKind::Const(_) => {
                            if let Some(slot) = val_is_const.get_mut(ri) {
                                *slot = true;
                            }
                        }
                        OpKind::NativeRc(rc) => {
                            if let Some(parents) = val_ptr_parents.get_mut(ri) {
                                rc.for_each_use(|u| parents.push(u));
                            }
                        }
                        OpKind::NativeVec(nv) => {
                            if let Some(parents) = val_ptr_parents.get_mut(ri) {
                                nv.action.for_each_use(|u| parents.push(u));
                            }
                        }
                        OpKind::SoaVec(soa) => {
                            if let Some(parents) = val_ptr_parents.get_mut(ri) {
                                soa.action.for_each_use(|u| parents.push(u));
                            }
                        }
                        OpKind::SetField { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellStore { .. }
                        | OpKind::StoreThrough { .. }
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Host { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::SpillWrite { .. }
                        | OpKind::NativeMap(_)
                        | OpKind::VtableEq { .. } => {}
                    }
                }
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        if let Some(stores) = cell_stores.get_mut(cell.0 as usize) {
                            stores.push(*v);
                        }
                    }
                    OpKind::SetField { base, v, .. } => {
                        if let Some(deps) = val_deps.get_mut(base.0 as usize) {
                            deps.push(*v);
                        }
                        if let Some(sdeps) = val_deps_scalar.get_mut(base.0 as usize) {
                            sdeps.push(*v);
                        }
                        if let Some(parents) = val_ptr_parents.get_mut(base.0 as usize) {
                            parents.push(*v);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        mutable,
                        ..
                    } => {
                        if *mutable {
                            if let Some(slot) = mut_addr_taken_cells.get_mut(cell.0 as usize) {
                                *slot = true;
                            }
                        }
                    }
                    OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } => {
                        if let Some(slot) = mut_addr_taken_cells.get_mut(cell.0 as usize) {
                            *slot = true;
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        store_throughs.push((*ptr, *v));
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        let intr = IntrinsicId::from_interns(interns, *name);
                        if intr == IntrinsicId::CopyNonOverlapping && args.len() == 3 {
                            store_throughs.push((args[1], args[0]));
                        } else if intr == IntrinsicId::WriteViaMove && args.len() == 2 {
                            store_throughs.push((args[0], args[1]));
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if let mires_jir_ssa::repr::SoaVecAction::PtrCopy { src, dst, .. } =
                            soa.action
                        {
                            store_throughs.push((dst, src));
                        }
                    }
                    // `OpKind::Drop` never takes an address or inspects constant values in any
                    // static B1 analysis; omit from `mut_addr_taken_cells` so droppable
                    // `String`/`Vec` locals with unwind drops are not falsely tainted.
                    OpKind::Drop { .. }
                    | OpKind::Const(_)
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::BorrowView {
                        root: Root::Value(_),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(_),
                        ..
                    }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Host { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
            block.term.for_each_target(|t| {
                let params = &func.blocks[t.block].params;
                for (&arg, &param) in t.args.iter().zip(params.iter()) {
                    if let Some(deps) = val_deps.get_mut(param.0 as usize) {
                        deps.push(arg);
                    }
                    if let Some(sdeps) = val_deps_scalar.get_mut(param.0 as usize) {
                        sdeps.push(arg);
                    }
                    if let Some(parents) = val_ptr_parents.get_mut(param.0 as usize) {
                        parents.push(arg);
                    }
                }
            });
        }

        let mut escaped_cells = vec![false; n_cells];
        let mut escaped_allocs = vec![false; n_vals];
        let mut escaped_ptr_vals = vec![false; n_vals];

        // Mark conservative pointer escapes so `propagate_back_str` only spares a `StoreThrough`
        // into a local `Cell` or fresh `GlobalAllocator` buffer when its pointer never escaped to
        // an opaque call/memory store that an alias `Deref` could read from.
        if !store_throughs.is_empty() {
            let mut cell_escape_seeds: Vec<ValueId> = Vec::new();
            let mut alloc_escape_seeds: Vec<ValueId> = Vec::new();
            let mut ptr_escape_seeds: Vec<ValueId> = Vec::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            let is_safe_result_std =
                                is_safe_result_std_call(func, interns, op, callee, args, semantic);
                            let is_non_mutating_host_intr =
                                matches!(semantic, CallSemantic::Host(_))
                                    && matches!(
                                        call_host_intrinsic(op, interns),
                                        Some(
                                            HostIntrinsic::Erase
                                                | HostIntrinsic::Read
                                                | HostIntrinsic::RawToJs
                                                | HostIntrinsic::OpaqueToJs
                                                | HostIntrinsic::RawFromJs
                                                | HostIntrinsic::OpaqueFromJs
                                                | HostIntrinsic::ArrLit
                                                | HostIntrinsic::ObjLit
                                                | HostIntrinsic::PropGet
                                                | HostIntrinsic::PropSet
                                                | HostIntrinsic::SlotGet
                                                | HostIntrinsic::SlotSet
                                                | HostIntrinsic::BoxNew
                                                | HostIntrinsic::BoxVal
                                                | HostIntrinsic::BoxRef
                                                | HostIntrinsic::BoxMut
                                                | HostIntrinsic::BoxTake
                                                | HostIntrinsic::BoxDrop
                                                | HostIntrinsic::BoxAlive
                                        )
                                    );
                            callee.for_each_use(|u| {
                                cell_escape_seeds.push(u);
                                alloc_escape_seeds.push(u);
                                ptr_escape_seeds.push(u);
                            });
                            for &a in args {
                                cell_escape_seeds.push(a);
                                if !is_safe_result_std {
                                    alloc_escape_seeds.push(a);
                                    if !is_non_mutating_host_intr {
                                        ptr_escape_seeds.push(a);
                                    }
                                }
                            }
                        }
                        OpKind::Intrinsic { name, args, .. } => {
                            let intr = IntrinsicId::from_interns(interns, *name);
                            let intr_str = interns.str(*name);
                            if intr == IntrinsicId::CopyNonOverlapping && args.len() == 3 {
                                cell_escape_seeds.push(args[0]);
                                alloc_escape_seeds.push(args[0]);
                                ptr_escape_seeds.push(args[0]);
                            } else if intr == IntrinsicId::WriteViaMove && args.len() == 2 {
                                cell_escape_seeds.push(args[1]);
                                alloc_escape_seeds.push(args[1]);
                                ptr_escape_seeds.push(args[1]);
                            } else if matches!(intr_str, Some("offset" | "arith_offset"))
                                && op.result.is_some()
                            {
                                // Pointer provenance is linked via `val_ptr_parents[res] -> args[0]`,
                                // so any downstream escape of `res` marks the base cell/alloc escaped.
                            } else {
                                for &a in args {
                                    cell_escape_seeds.push(a);
                                    alloc_escape_seeds.push(a);
                                    ptr_escape_seeds.push(a);
                                }
                            }
                        }
                        OpKind::Host { args, .. } => {
                            for &a in args {
                                cell_escape_seeds.push(a);
                                alloc_escape_seeds.push(a);
                                ptr_escape_seeds.push(a);
                            }
                        }
                        OpKind::NativeMap(m) => {
                            m.action.for_each_use(|u| {
                                cell_escape_seeds.push(u);
                                alloc_escape_seeds.push(u);
                                ptr_escape_seeds.push(u);
                            });
                        }
                        OpKind::NativeRc(rc) => {
                            rc.for_each_use(|u| {
                                cell_escape_seeds.push(u);
                                alloc_escape_seeds.push(u);
                                ptr_escape_seeds.push(u);
                            });
                        }
                        OpKind::NativeVec(nv) => {
                            nv.action.for_each_use(|u| {
                                cell_escape_seeds.push(u);
                                alloc_escape_seeds.push(u);
                                ptr_escape_seeds.push(u);
                            });
                        }
                        OpKind::SoaVec(soa) => {
                            soa.action.for_each_use(|u| {
                                cell_escape_seeds.push(u);
                                alloc_escape_seeds.push(u);
                                ptr_escape_seeds.push(u);
                            });
                        }
                        OpKind::StoreThrough { v, .. }
                        | OpKind::CellStore { v, .. }
                        | OpKind::SetField { v, .. }
                        | OpKind::SpillWrite { v, .. } => {
                            cell_escape_seeds.push(*v);
                            alloc_escape_seeds.push(*v);
                            ptr_escape_seeds.push(*v);
                        }
                        OpKind::Aggregate { fields, .. } => {
                            for &f in fields {
                                cell_escape_seeds.push(f);
                                alloc_escape_seeds.push(f);
                                ptr_escape_seeds.push(f);
                            }
                        }
                        OpKind::Repeat { v, .. } => {
                            cell_escape_seeds.push(*v);
                            alloc_escape_seeds.push(*v);
                            ptr_escape_seeds.push(*v);
                        }
                        OpKind::Const(_)
                        | OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Field { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::SetDiscriminant { .. }
                        | OpKind::CellAlloc(_)
                        | OpKind::CellLoad(_)
                        | OpKind::BorrowView { .. }
                        | OpKind::RawView { .. }
                        | OpKind::SliceView { .. }
                        | OpKind::Deref(_)
                        | OpKind::Binary { .. }
                        | OpKind::Unary { .. }
                        | OpKind::Cast { .. }
                        | OpKind::Drop { .. }
                        | OpKind::Assert { .. }
                        | OpKind::SpillRead(_)
                        | OpKind::VtableEq { .. } => {}
                    }
                }
                match &block.term {
                    RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                        cell_escape_seeds.push(*v);
                        alloc_escape_seeds.push(*v);
                        ptr_escape_seeds.push(*v);
                    }
                    RTerm::Goto(_)
                    | RTerm::Switch { .. }
                    | RTerm::Return(None)
                    | RTerm::Throw(None)
                    | RTerm::Unreachable
                    | RTerm::Invoke { .. } => {}
                }
            }

            let mut cell_vis = vec![false; n_vals];
            while let Some(v) = cell_escape_seeds.pop() {
                let vi = v.0 as usize;
                if vi >= n_vals || cell_vis[vi] {
                    continue;
                }
                cell_vis[vi] = true;
                if let Some(Some(c)) = val_addr_cell.get(vi) {
                    if let Some(slot) = escaped_cells.get_mut(c.0 as usize) {
                        *slot = true;
                    }
                }
                for &p in &val_ptr_parents[vi] {
                    if !cell_vis.get(p.0 as usize).copied().unwrap_or(true) {
                        cell_escape_seeds.push(p);
                    }
                }
            }

            let mut alloc_vis = vec![false; n_vals];
            while let Some(v) = alloc_escape_seeds.pop() {
                let vi = v.0 as usize;
                if vi >= n_vals || alloc_vis[vi] {
                    continue;
                }
                alloc_vis[vi] = true;
                if val_def_is_fresh_alloc.get(vi).copied().unwrap_or(false) {
                    escaped_allocs[vi] = true;
                }
                for &p in &val_ptr_parents[vi] {
                    if !alloc_vis.get(p.0 as usize).copied().unwrap_or(true) {
                        alloc_escape_seeds.push(p);
                    }
                }
            }

            let mut ptr_vis = vec![false; n_vals];
            while let Some(v) = ptr_escape_seeds.pop() {
                let vi = v.0 as usize;
                if vi >= n_vals || ptr_vis[vi] {
                    continue;
                }
                ptr_vis[vi] = true;
                if !val_is_const.get(vi).copied().unwrap_or(false) {
                    escaped_ptr_vals[vi] = true;
                }
                for &p in &val_ptr_parents[vi] {
                    if !ptr_vis.get(p.0 as usize).copied().unwrap_or(true) {
                        ptr_escape_seeds.push(p);
                    }
                }
            }
        }

        Self {
            val_deps,
            val_deps_scalar,
            val_deref_src,
            val_def_cell,
            val_load_cell,
            val_addr_cell,
            val_addr_val,
            val_ptr_parents,
            val_def_is_fresh_alloc,
            cell_stores,
            mut_addr_taken_cells,
            escaped_cells,
            escaped_allocs,
            escaped_ptr_vals,
            store_throughs,
            deref_results,
        }
    }

    /// 2-channel scalar sensitivity backward fixpoint separating pointer-address operations
    /// (`Switch(cur_ptr == end)`, `Offset(ptr, 1)`, `Discriminant(Option<&T>)`) from reading
    /// pointed-to contents (`Deref(p)` feeding a sensitive sink, mutable borrows, or escaping
    /// pointer arguments).
    fn propagate_back_scalar(
        &self,
        val_sens: &mut [bool],
        ptr_sens: &mut [bool],
        cell_sens: &mut [bool],
        cell_ptr_sens: &mut [bool],
    ) {
        let mut vq: Vec<ValueId> = val_sens
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(ValueId(i as u32)))
            .collect();
        let mut pq: Vec<ValueId> = ptr_sens
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(ValueId(i as u32)))
            .collect();
        let mut cq: Vec<CellId> = cell_sens
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(CellId(i as u32)))
            .collect();
        let mut cpq: Vec<CellId> = cell_ptr_sens
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(CellId(i as u32)))
            .collect();

        while !vq.is_empty() || !pq.is_empty() || !cq.is_empty() || !cpq.is_empty() {
            while let Some(v) = vq.pop() {
                let vi = v.0 as usize;
                if let Some(deps) = self.val_deps_scalar.get(vi) {
                    for &u in deps {
                        if let Some(slot) = val_sens.get_mut(u.0 as usize) {
                            if !*slot {
                                *slot = true;
                                vq.push(u);
                            }
                        }
                    }
                }
                if let Some(Some(p)) = self.val_deref_src.get(vi) {
                    if let Some(slot) = ptr_sens.get_mut(p.0 as usize) {
                        if !*slot {
                            *slot = true;
                            pq.push(*p);
                        }
                    }
                }
                if let Some(Some(cell)) = self.val_load_cell.get(vi) {
                    if let Some(slot) = cell_sens.get_mut(cell.0 as usize) {
                        if !*slot {
                            *slot = true;
                            cq.push(*cell);
                        }
                    }
                }
            }
            while let Some(v) = pq.pop() {
                let vi = v.0 as usize;
                if let Some(deps) = self.val_deps_scalar.get(vi) {
                    for &u in deps {
                        let ui = u.0 as usize;
                        if let Some(slot) = val_sens.get_mut(ui) {
                            if !*slot {
                                *slot = true;
                                vq.push(u);
                            }
                        }
                        if let Some(slot) = ptr_sens.get_mut(ui) {
                            if !*slot {
                                *slot = true;
                                pq.push(u);
                            }
                        }
                    }
                }
                if let Some(Some(p)) = self.val_deref_src.get(vi) {
                    if let Some(slot) = ptr_sens.get_mut(p.0 as usize) {
                        if !*slot {
                            *slot = true;
                            pq.push(*p);
                        }
                    }
                }
                if let Some(Some(cell)) = self.val_load_cell.get(vi) {
                    if let Some(slot) = cell_ptr_sens.get_mut(cell.0 as usize) {
                        if !*slot {
                            *slot = true;
                            cpq.push(*cell);
                        }
                    }
                }
                if let Some(Some(cell)) = self.val_addr_cell.get(vi) {
                    if let Some(slot) = cell_sens.get_mut(cell.0 as usize) {
                        if !*slot {
                            *slot = true;
                            cq.push(*cell);
                        }
                    }
                    if let Some(slot) = cell_ptr_sens.get_mut(cell.0 as usize) {
                        if !*slot {
                            *slot = true;
                            cpq.push(*cell);
                        }
                    }
                }
                if let Some(Some(target)) = self.val_addr_val.get(vi) {
                    let ti = target.0 as usize;
                    if let Some(slot) = val_sens.get_mut(ti) {
                        if !*slot {
                            *slot = true;
                            vq.push(*target);
                        }
                    }
                    if let Some(slot) = ptr_sens.get_mut(ti) {
                        if !*slot {
                            *slot = true;
                            pq.push(*target);
                        }
                    }
                }
            }
            while let Some(c) = cq.pop() {
                if let Some(stores) = self.cell_stores.get(c.0 as usize) {
                    for &sv in stores {
                        if let Some(slot) = val_sens.get_mut(sv.0 as usize) {
                            if !*slot {
                                *slot = true;
                                vq.push(sv);
                            }
                        }
                    }
                }
            }
            while let Some(c) = cpq.pop() {
                if let Some(stores) = self.cell_stores.get(c.0 as usize) {
                    for &sv in stores {
                        let svi = sv.0 as usize;
                        if let Some(slot) = val_sens.get_mut(svi) {
                            if !*slot {
                                *slot = true;
                                vq.push(sv);
                            }
                        }
                        if let Some(slot) = ptr_sens.get_mut(svi) {
                            if !*slot {
                                *slot = true;
                                pq.push(sv);
                            }
                        }
                    }
                }
            }
        }
    }

    fn propagate_back(&self, val_sens: &mut [bool], cell_sens: &mut [bool]) {
        let mut vq: Vec<ValueId> = val_sens
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(ValueId(i as u32)))
            .collect();
        let mut cq: Vec<CellId> = cell_sens
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(CellId(i as u32)))
            .collect();
        while !vq.is_empty() || !cq.is_empty() {
            while let Some(v) = vq.pop() {
                let vi = v.0 as usize;
                if let Some(deps) = self.val_deps.get(vi) {
                    for &u in deps {
                        if let Some(slot) = val_sens.get_mut(u.0 as usize) {
                            if !*slot {
                                *slot = true;
                                vq.push(u);
                            }
                        }
                    }
                }
                if let Some(Some(cell)) = self.val_def_cell.get(vi) {
                    if let Some(slot) = cell_sens.get_mut(cell.0 as usize) {
                        if !*slot {
                            *slot = true;
                            cq.push(*cell);
                        }
                    }
                }
            }
            while let Some(c) = cq.pop() {
                if let Some(stores) = self.cell_stores.get(c.0 as usize) {
                    for &sv in stores {
                        if let Some(slot) = val_sens.get_mut(sv.0 as usize) {
                            if !*slot {
                                *slot = true;
                                vq.push(sv);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Fail-closed string-sensitivity backward propagation across `CellLoad`, `BorrowView`,
    /// `RawView`, `CellStore`, `Deref`, and pointer-scoped `StoreThrough` / `CopyNonOverlapping`
    /// / `WriteViaMove`, iterating to fixpoint without falsely tainting unescaped local cells or
    /// fresh `GlobalAllocator` buffers (e.g. `vec![Todo { title: String::from("...") }]`).
    fn propagate_back_str(&self, val_sens: &mut [bool], cell_sens: &mut [bool]) {
        self.propagate_back(val_sens, cell_sens);
        if self.store_throughs.is_empty() {
            return;
        }
        let n_vals = self.val_ptr_parents.len();
        let mut vis_stamp = vec![0u32; n_vals];
        let mut stamp = 0u32;
        let mut ptr_work: Vec<ValueId> = Vec::new();
        loop {
            let any_mut_cell_sens = cell_sens
                .iter()
                .zip(self.mut_addr_taken_cells.iter())
                .any(|(&cs, &mut_taken)| cs && mut_taken);
            let any_deref_sens = self
                .deref_results
                .iter()
                .any(|&d| val_sens.get(d.0 as usize).copied().unwrap_or(false));
            let any_escaped_ptr_sens = val_sens
                .iter()
                .zip(self.escaped_ptr_vals.iter())
                .any(|(&vs, &esc)| vs && esc);
            let any_opaque_alias_sens = any_mut_cell_sens || any_deref_sens || any_escaped_ptr_sens;
            let mut changed = false;
            for &(ptr, v) in &self.store_throughs {
                if val_sens.get(v.0 as usize).copied().unwrap_or(true) {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    vis_stamp.fill(0);
                    stamp = 1;
                }
                ptr_work.clear();
                ptr_work.push(ptr);
                let mut is_sens = val_sens.get(ptr.0 as usize).copied().unwrap_or(true);
                let mut saw_known_origin = false;
                while !is_sens {
                    let Some(cur) = ptr_work.pop() else {
                        break;
                    };
                    let ci = cur.0 as usize;
                    if ci >= n_vals {
                        is_sens = true;
                        break;
                    }
                    if vis_stamp[ci] == stamp {
                        continue;
                    }
                    vis_stamp[ci] = stamp;
                    if val_sens.get(ci).copied().unwrap_or(true) {
                        is_sens = true;
                        break;
                    }
                    if let Some(Some(c)) = self.val_addr_cell.get(ci) {
                        saw_known_origin = true;
                        let cell_i = c.0 as usize;
                        if cell_sens.get(cell_i).copied().unwrap_or(true)
                            || (self.escaped_cells.get(cell_i).copied().unwrap_or(true)
                                && any_deref_sens)
                        {
                            is_sens = true;
                            break;
                        }
                        continue;
                    }
                    if let Some(Some(c)) = self.val_load_cell.get(ci) {
                        let cell_i = c.0 as usize;
                        if cell_sens.get(cell_i).copied().unwrap_or(true)
                            || (self.escaped_cells.get(cell_i).copied().unwrap_or(true)
                                && any_deref_sens)
                        {
                            is_sens = true;
                            break;
                        }
                        let stores = self
                            .cell_stores
                            .get(cell_i)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]);
                        if (stores.is_empty()
                            || self
                                .mut_addr_taken_cells
                                .get(cell_i)
                                .copied()
                                .unwrap_or(true))
                            && any_opaque_alias_sens
                        {
                            is_sens = true;
                            break;
                        }
                        ptr_work.extend(stores.iter().copied());
                        continue;
                    }
                    if self
                        .val_def_is_fresh_alloc
                        .get(ci)
                        .copied()
                        .unwrap_or(false)
                    {
                        saw_known_origin = true;
                        if self.escaped_allocs.get(ci).copied().unwrap_or(true) && any_deref_sens {
                            is_sens = true;
                            break;
                        }
                        continue;
                    }
                    let parents = &self.val_ptr_parents[ci];
                    if parents.is_empty() {
                        if any_opaque_alias_sens {
                            is_sens = true;
                            break;
                        }
                    } else {
                        ptr_work.extend(parents.iter().copied());
                    }
                }
                if !is_sens && !saw_known_origin && any_opaque_alias_sens {
                    is_sens = true;
                }
                if is_sens {
                    if let Some(slot) = val_sens.get_mut(v.0 as usize) {
                        *slot = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
            self.propagate_back(val_sens, cell_sens);
        }
    }
}

/// Shared fail-closed string-sensitivity classification for `CallSemantic::Host(_)` ops across
/// both non-React and React equivalence hashing.
///
/// Value-passing host intrinsics (including `HostBox` wrappers `BoxNew`/`BoxVal`/`BoxRef`/
/// `BoxMut`/`BoxTake`/`BoxDrop`/`BoxAlive`) never inspect string literal bytes as property keys or
/// markers; `ObjLit` marks even-indexed property keys; `PropGet`/`PropSet` mark `args[1]` (the
/// property key); all other host calls (`Extern`, `Block`, `Map`, `Invoke`, `Construct`,
/// `Callback*`, `Once`, `Init`, etc.) mark every argument fail-closed.
fn mark_host_call_str_sensitivity(
    op: &Op,
    args: &[ValueId],
    interns: &Interns,
    mut mark_str: impl FnMut(ValueId),
) {
    let intr = call_host_intrinsic(op, interns);
    if matches!(
        intr,
        Some(
            HostIntrinsic::Erase
                | HostIntrinsic::Read
                | HostIntrinsic::RawToJs
                | HostIntrinsic::OpaqueToJs
                | HostIntrinsic::RawFromJs
                | HostIntrinsic::OpaqueFromJs
                | HostIntrinsic::ArrLit
                | HostIntrinsic::SlotGet
                | HostIntrinsic::SlotSet
                | HostIntrinsic::BoxNew
                | HostIntrinsic::BoxVal
                | HostIntrinsic::BoxRef
                | HostIntrinsic::BoxMut
                | HostIntrinsic::BoxTake
                | HostIntrinsic::BoxDrop
                | HostIntrinsic::BoxAlive
        )
    ) {
        // Value-passing and HostBox intrinsics never interpret string operands as property keys.
    } else if intr == Some(HostIntrinsic::ObjLit) {
        for (i, &a) in args.iter().enumerate() {
            if i % 2 == 0 {
                mark_str(a);
            }
        }
    } else if matches!(intr, Some(HostIntrinsic::PropGet | HostIntrinsic::PropSet)) {
        if let Some(&key_arg) = args.get(1) {
            mark_str(key_arg);
        }
    } else {
        for &a in args {
            mark_str(a);
        }
    }
}

fn const_tree_references_static(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Static(_),
            ..
        }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => true,
        ConstTree::Aggregate(elems)
        | ConstTree::Variant { fields: elems, .. }
        | ConstTree::Slice(elems)
        | ConstTree::ConstSlot {
            elements: elems, ..
        } => elems.iter().any(const_tree_references_static),
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            const_tree_references_static(inner)
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Global {
            target: GlobalReference::Function(_) | GlobalReference::Type(_),
            ..
        }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. } => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarEquivMode {
    /// Standard non-React B1 equivalence across all 11 analyses.
    Standard,
    /// `opt::dead_static_once` mode for functions referencing a `Static`: forward-taints static
    /// pointers so any scalar passed alongside a static pointer fails closed while unrelated
    /// scalars stay erasable.
    DsoStaticAware,
    /// `opt::dead_static_once` thin-pointer scalar-reader callee mode: preserves 100% of scalar
    /// literals while still erasing safe non-marker display strings.
    PreserveAll,
}

/// Classifies the fail-closed scalar equivalence mode required by `opt::dead_static_once` for
/// `func`:
/// - Thin-pointer scalar-reader callees (`eval_pure_scalar_reader_call` shape) -> `PreserveAll`
/// - Functions directly referencing any `Static` -> `DsoStaticAware`
/// - All other functions -> `Standard`
fn dso_scalar_equiv_mode(func: &Func, interns: &Interns) -> ScalarEquivMode {
    let types = &interns.types;
    let is_thin_ptr_reader_callee = is_pure_prim_scalar_ty(interns, func.sig.result)
        && func.sig.arguments.iter().any(|&ty| {
            let Some(desc) = types.get(types.peeled(ty)) else {
                return false;
            };
            let (TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
                desc.kind
            else {
                return false;
            };
            types
                .get(types.peeled(pointee))
                .is_some_and(|pt| pt.layout.is_sized())
        });
    if is_thin_ptr_reader_callee {
        return ScalarEquivMode::PreserveAll;
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            if matches!(&op.kind, OpKind::Const(tree) if const_tree_references_static(tree)) {
                return ScalarEquivMode::DsoStaticAware;
            }
        }
    }
    ScalarEquivMode::Standard
}

/// Computes forward pointer-taint from `Const(Global(Static) | StaticField | StaticSlice)` across
/// pointer-carrying ops (excluding `Deref` / calls returning a pure primitive scalar) so
/// `ScalarEquivMode::DsoStaticAware` fails closed on every static-read call argument or static
/// store while sparing unrelated scalars in the same function.
fn compute_static_ptr_taint(func: &Func, interns: &Interns) -> Vec<bool> {
    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let mut val_taint = vec![false; n_vals];
    let mut cell_taint = vec![false; n_cells];

    for block in &func.blocks {
        for op in block.all_ops() {
            if let (Some(res), OpKind::Const(tree)) = (op.result, &op.kind) {
                if const_tree_references_static(tree) {
                    if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                        *slot = true;
                    }
                }
            }
        }
    }

    let is_tainted = |vt: &[bool], v: ValueId| vt.get(v.0 as usize).copied().unwrap_or(false);
    let mut changed = true;
    while changed {
        changed = false;
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        if is_tainted(&val_taint, *v) {
                            if let Some(slot) = cell_taint.get_mut(cell.0 as usize) {
                                if !*slot {
                                    *slot = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::SetField { base, v, .. } => {
                        if is_tainted(&val_taint, *v) {
                            if let Some(slot) = val_taint.get_mut(base.0 as usize) {
                                if !*slot {
                                    *slot = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::CellLoad(cell)
                    | OpKind::BorrowView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } => {
                        if let Some(res) = op.result {
                            if cell_taint.get(cell.0 as usize).copied().unwrap_or(false) {
                                if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                                    if !*slot {
                                        *slot = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Copy(s)
                    | OpKind::Move(s)
                    | OpKind::Cast { v: s, .. }
                    | OpKind::BorrowView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(s),
                        ..
                    }
                    | OpKind::SliceView { ptr: s, .. }
                    | OpKind::Field { base: s, .. }
                    | OpKind::Repeat { v: s, .. }
                    | OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: s,
                        ..
                    } => {
                        if let Some(res) = op.result {
                            if is_tainted(&val_taint, *s) {
                                if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                                    if !*slot {
                                        *slot = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Aggregate { fields, .. } => {
                        if let Some(res) = op.result {
                            if fields.iter().any(|&f| is_tainted(&val_taint, f)) {
                                if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                                    if !*slot {
                                        *slot = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Deref(p) => {
                        if let Some(res) = op.result {
                            let res_is_prim = func
                                .values
                                .get(res)
                                .is_some_and(|vd| is_pure_prim_scalar_ty(interns, vd.ty));
                            if !res_is_prim && is_tainted(&val_taint, *p) {
                                if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                                    if !*slot {
                                        *slot = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Call { args, .. } | OpKind::Intrinsic { args, .. } => {
                        if let Some(res) = op.result {
                            let res_is_prim = func
                                .values
                                .get(res)
                                .is_some_and(|vd| is_pure_prim_scalar_ty(interns, vd.ty));
                            if !res_is_prim && args.iter().any(|&a| is_tainted(&val_taint, a)) {
                                if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                                    if !*slot {
                                        *slot = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::NativeRc(rc) => {
                        if let Some(res) = op.result {
                            let res_is_prim = func
                                .values
                                .get(res)
                                .is_some_and(|vd| is_pure_prim_scalar_ty(interns, vd.ty));
                            let mut any_tainted = false;
                            rc.for_each_use(|u| {
                                if is_tainted(&val_taint, u) {
                                    any_tainted = true;
                                }
                            });
                            if !res_is_prim && any_tainted {
                                if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                                    if !*slot {
                                        *slot = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::NativeVec(nv) => {
                        if let Some(res) = op.result {
                            let res_is_prim = func
                                .values
                                .get(res)
                                .is_some_and(|vd| is_pure_prim_scalar_ty(interns, vd.ty));
                            let mut any_tainted = false;
                            nv.action.for_each_use(|u| {
                                if is_tainted(&val_taint, u) {
                                    any_tainted = true;
                                }
                            });
                            if !res_is_prim && any_tainted {
                                if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                                    if !*slot {
                                        *slot = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::SoaVec(soa) => {
                        if let Some(res) = op.result {
                            let res_is_prim = func
                                .values
                                .get(res)
                                .is_some_and(|vd| is_pure_prim_scalar_ty(interns, vd.ty));
                            let mut any_tainted = false;
                            soa.action.for_each_use(|u| {
                                if is_tainted(&val_taint, u) {
                                    any_tainted = true;
                                }
                            });
                            if !res_is_prim && any_tainted {
                                if let Some(slot) = val_taint.get_mut(res.0 as usize) {
                                    if !*slot {
                                        *slot = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Host { .. }
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::VtableEq { .. } => {}
                }
            }
            block.term.for_each_target(|t| {
                let params = &func.blocks[t.block].params;
                for (&arg, &param) in t.args.iter().zip(params.iter()) {
                    if is_tainted(&val_taint, arg) {
                        if let Some(slot) = val_taint.get_mut(param.0 as usize) {
                            if !*slot {
                                *slot = true;
                                changed = true;
                            }
                        }
                    }
                }
            });
        }
    }
    val_taint
}

/// True iff `func` matches the structural shape that `heap::isolation::refine::eval_pure_const_0arg_callee`
/// can constant-evaluate (0-arg function whose reachable blocks contain strictly `Const`/`Copy`/
/// `Move`/`Drop(None)`/0-arg `Direct` calls).
fn is_pure_const_0arg_candidate(func: &Func, interns: &Interns) -> bool {
    if !func.params().is_empty() {
        return false;
    }
    let reached = crate::analysis::byte_views::reachable_blocks(func, &interns.types);
    reached.into_iter().all(|b_id| {
        let Some(block) = func.blocks.get(b_id) else {
            return true;
        };
        block.all_ops().all(|op| match &op.kind {
            OpKind::Const(_) | OpKind::Copy(_) | OpKind::Move(_) => true,
            OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
            OpKind::Call {
                callee: RCallee::Direct { .. },
                args,
                ..
            } => args.is_empty(),
            OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. }
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. }
            | OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Assert { .. }
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. }
            | OpKind::NativeMap(_)
            | OpKind::NativeRc(_)
            | OpKind::NativeVec(_)
            | OpKind::SoaVec(_)
            | OpKind::VtableEq { .. } => false,
        })
    })
}

fn callee_body_is_ordinary(
    link_name: StrId,
    interns: &Interns,
    table: Option<&BTreeMap<JsName, LinkItem>>,
) -> bool {
    let Some(tbl) = table else {
        return false;
    };
    let Some(name_str) = interns.str(link_name) else {
        return false;
    };
    let Some(item) = tbl.get(name_str) else {
        return false;
    };
    item.kind == ItemKind::Fn && matches!(item.jir.semantic(), Some(BodySemantic::Ordinary))
}

/// Computes the fail-closed lookup key for `PostOB1MemCache::fn_equiv_by_exact` by committing
/// both the caller's exact digest AND the exact table-dependent `callee_body_is_ordinary`
/// classification of every `CallSemantic::Ordinary` + `RCallee::Direct` call in `func`.
fn non_react_equiv_cache_key(
    exact: Hash128,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.post_o_cache.fn_equiv_key.v1\0");
    h.write(&exact.to_bytes());
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                h.write(&[u8::from(callee_body_is_ordinary(
                    *link_name,
                    interns,
                    Some(table),
                ))]);
            }
        }
    }
    h.finish()
}

/// Computes the fail-closed non-React literal-blind structural equivalence digest for one function.
///
/// Only erases:
/// - Pure primitive `ConstTree::Scalar { bits, width }` with `bits > 8` and `!is_sentinel`
///   (and `bits > 63` when flowing into `BitAnd`), when the value NEVER flows (even through loop
///   phis, cells, or aggregates) into `Switch`, non-`Ordinary` / non-`Direct` `Call`, `Intrinsic`,
///   `Host`, `NativeMap`, `Cast`, `Assert`, `Repeat`, `SliceView`, `BorrowView`/`RawView` index,
///   `StoreThrough`, `BinaryOp::{Offset, Div, Rem, Cmp}`, or pure constant 0-arg `Return`.
/// - Non-marker `ConstTree::Str` bytes (retaining `is_empty()` and `is_ascii()`) when the string
///   never flows into `Host`, `Intrinsic`, `CallSemantic::Host`, `RCallee::Runtime`, or
///   `RCallee::Foreign`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "convenience wrapper without link table used in post_o_cache unit tests"
    )
)]
pub(crate) fn compute_non_react_equiv_hash(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    type_table_digest: Hash128,
) -> Hash128 {
    compute_non_react_equiv_hash_with_table(name, item, func, interns, type_table_digest, None)
}

pub(crate) fn compute_non_react_equiv_hash_with_table(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    type_table_digest: Hash128,
    table: Option<&BTreeMap<JsName, LinkItem>>,
) -> Hash128 {
    compute_non_react_equiv_hash_inner(
        name,
        item,
        func,
        interns,
        type_table_digest,
        table,
        ScalarEquivMode::Standard,
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive op-by-op scalar, pointer-content, bitand, DSO static-ptr, and string sensitivity classification"
)]
fn compute_non_react_equiv_hash_inner(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    type_table_digest: Hash128,
    table: Option<&BTreeMap<JsName, LinkItem>>,
    scalar_mode: ScalarEquivMode,
) -> Hash128 {
    let erase_scalars = scalar_mode != ScalarEquivMode::PreserveAll;
    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let deps = BackwardDepGraph::build(func, interns);
    struct EquivSensMarks {
        scalar: Vec<bool>,
        ptr: Vec<bool>,
        bitand: Vec<bool>,
        str_s: Vec<bool>,
    }
    impl EquivSensMarks {
        fn mark_scalar(&mut self, v: ValueId) {
            if let Some(slot) = self.scalar.get_mut(v.0 as usize) {
                *slot = true;
            }
        }
        fn mark_ptr(&mut self, v: ValueId) {
            if let Some(slot) = self.ptr.get_mut(v.0 as usize) {
                *slot = true;
            }
        }
        fn mark_scalar_and_ptr(&mut self, v: ValueId) {
            self.mark_scalar(v);
            self.mark_ptr(v);
        }
        fn mark_bitand(&mut self, v: ValueId) {
            if let Some(slot) = self.bitand.get_mut(v.0 as usize) {
                *slot = true;
            }
        }
        fn mark_str(&mut self, v: ValueId) {
            if let Some(slot) = self.str_s.get_mut(v.0 as usize) {
                *slot = true;
            }
        }
    }

    let mut marks = EquivSensMarks {
        scalar: vec![false; n_vals],
        ptr: vec![false; n_vals],
        bitand: vec![false; n_vals],
        str_s: vec![false; n_vals],
    };
    let mut scalar_cell_sens = deps.mut_addr_taken_cells.clone();
    let mut scalar_cell_ptr_sens = deps.mut_addr_taken_cells.clone();
    let mut bitand_ptr_sens = vec![false; n_vals];
    let mut bitand_cell = vec![false; n_cells];
    let mut bitand_cell_ptr = vec![false; n_cells];
    let mut str_cell_sens = vec![false; n_cells];
    let static_ptr_taint = (scalar_mode == ScalarEquivMode::DsoStaticAware)
        .then(|| compute_static_ptr_taint(func, interns));

    let is_pure_0arg = is_pure_const_0arg_candidate(func, interns);
    let is_all_float_val = |v: ValueId| -> bool {
        func.values
            .get(v)
            .is_some_and(|vd| is_all_float_ty(interns, vd.ty))
    };
    let is_immut_float_ref_val = |v: ValueId| -> bool {
        func.values
            .get(v)
            .is_some_and(|vd| is_immutable_all_float_ref_ty(interns, vd.ty))
    };
    let is_prim_val = |v: ValueId| -> bool {
        func.values
            .get(v)
            .is_some_and(|vd| is_pure_prim_scalar_ty(interns, vd.ty))
    };
    let is_safe_ord_ref_val = |v: ValueId| -> bool {
        func.values
            .get(v)
            .is_some_and(|vd| is_safe_ordinary_prim_ref_arg(interns, vd.ty))
    };
    let ptr_pointee_is_all_float = |v: ValueId| -> bool {
        func.values.get(v).is_some_and(|vd| {
            let peeled = interns.types.peeled(vd.ty);
            matches!(
                interns.types.get(peeled).map(|d| &d.kind),
                Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
                    if is_all_float_ty(interns, *pointee)
            )
        })
    };
    let has_static_taint = |v: ValueId| -> bool {
        static_ptr_taint
            .as_ref()
            .and_then(|t| t.get(v.0 as usize).copied())
            .unwrap_or(false)
    };

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    callee.for_each_use(|u| marks.mark_scalar_and_ptr(u));
                    let static_call_tainted = args.iter().any(|&a| has_static_taint(a));
                    let is_host_call = matches!(semantic, CallSemantic::Host(_));
                    let is_rt_or_foreign =
                        matches!(callee, RCallee::Runtime { .. } | RCallee::Foreign { .. });
                    let plain_ordinary_direct = matches!(semantic, CallSemantic::Ordinary)
                        && matches!(
                            callee,
                            RCallee::Direct { link_name, .. }
                                if callee_body_is_ordinary(*link_name, interns, table)
                        );
                    let callee_is_raw_alloc_shim = matches!(
                        callee,
                        RCallee::Direct { link_name, .. }
                            if interns
                                .str(*link_name)
                                .is_some_and(crate::analysis::ptr_world::is_raw_alloc_shim_name)
                    );
                    let call_has_unsafe_arg = args.iter().any(|&a| {
                        !(is_prim_val(a) || is_all_float_val(a) || is_safe_ord_ref_val(a))
                    });
                    let call_returns_non_scalar = op.result.is_some_and(|r| {
                        func.values.get(r).is_none_or(|vd| {
                            let is_zst = interns
                                .types
                                .get(interns.types.peeled(vd.ty))
                                .is_some_and(|d| d.layout.is_zst());
                            !is_zst && !is_prim_val(r) && !is_all_float_val(r)
                        })
                    });
                    let safe_vec_idx =
                        !static_call_tainted && is_safe_vec_index_call(func, interns, op);
                    for (arg_idx, &a) in args.iter().enumerate() {
                        if static_call_tainted || is_host_call {
                            marks.mark_scalar_and_ptr(a);
                        } else if safe_vec_idx && arg_idx == 1 {
                            // Safe `Vec::index` / `Vec::index_mut` `usize` index into non-byte/
                            // non-u16/non-i64 element type is never read as a scalar constant by
                            // any of the 11 Post-O B1 analyses.
                        } else if is_rt_or_foreign
                            || !plain_ordinary_direct
                            || callee_is_raw_alloc_shim
                            || call_has_unsafe_arg
                        {
                            if !(is_all_float_val(a) || is_immut_float_ref_val(a)) {
                                marks.mark_scalar_and_ptr(a);
                            }
                        } else if call_returns_non_scalar {
                            if is_prim_val(a) {
                                marks.mark_scalar_and_ptr(a);
                            } else if is_safe_ord_ref_val(a) {
                                marks.mark_scalar(a);
                            } else if !is_all_float_val(a) {
                                marks.mark_scalar_and_ptr(a);
                            }
                        } else if !(is_prim_val(a) || is_all_float_val(a) || is_safe_ord_ref_val(a))
                        {
                            marks.mark_scalar_and_ptr(a);
                        }
                    }
                    if is_rt_or_foreign {
                        for &a in args {
                            marks.mark_str(a);
                        }
                    } else if is_host_call {
                        mark_host_call_str_sensitivity(op, args, interns, &mut |u| {
                            marks.mark_str(u);
                        });
                    } else if matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::BstrFindChar
                                | StandardOperation::BstrRfindChar
                                | StandardOperation::BstrFindStr
                                | StandardOperation::BstrRfindStr
                                | StandardOperation::StrChars
                                | StandardOperation::StrEncodeUtf16
                                | StandardOperation::StrLen
                                | StandardOperation::StrIsCharBoundary
                                | StandardOperation::StrByteAt
                                | StandardOperation::StrSliceUnchecked
                                | StandardOperation::StrIndex
                                | StandardOperation::StrGet
                                | StandardOperation::FormatArgsNew
                                | StandardOperation::FormatArgsToString
                                | StandardOperation::StringFmtWriteFmt
                        )
                    ) || op.result.into_iter().chain(args.iter().copied()).any(|v| {
                        func.values.get(v).is_some_and(|vd| {
                            let pt = crate::lower::js::value::pointee_of(&interns.types, vd.ty)
                                .unwrap_or(vd.ty);
                            interns
                                .types
                                .get(interns.types.peeled(pt))
                                .is_some_and(|d| {
                                    matches!(
                                        &d.kind,
                                        TypeKind::Adt {
                                            kind: AdtKind::Struct { name, .. },
                                            ..
                                        } if interns.str(*name) == Some("Arguments")
                                    )
                                })
                        })
                    }) {
                        // B1 matchers (`classify_host_bstr_find_char`, `match_fresh_chars_aggregate`,
                        // `match_encode_utf16_aggregate_with`, and `fmt_kernel` / `panic_fmt`
                        // `core::fmt::Arguments` consumers) inspect `ConstTree::Str` contents/lengths.
                        for &a in args {
                            marks.mark_str(a);
                        }
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let intr = IntrinsicId::from_interns(interns, *name);
                    let intr_str = interns.str(*name);
                    let static_intr_tainted = args.iter().any(|&a| has_static_taint(a));
                    let bit_inspecting_intr = matches!(
                        intr_str,
                        Some(
                            "transmute"
                                | "transmute_unchecked"
                                | "const_eval_select"
                                | "raw_eq"
                                | "compare_bytes"
                        )
                    );
                    let safe_offset =
                        !static_intr_tainted && is_safe_ptr_offset_op(func, interns, op);
                    for (arg_idx, &a) in args.iter().enumerate() {
                        if static_intr_tainted || bit_inspecting_intr {
                            marks.mark_scalar_and_ptr(a);
                        } else if safe_offset && arg_idx == 1 {
                            // Offset index on non-byte/u16/i64 pointer is never inspected.
                        } else if intr == IntrinsicId::CopyNonOverlapping
                            && args.len() == 3
                            && arg_idx == 0
                            && ptr_pointee_is_all_float(a)
                        {
                            // Copying pure-float source elements into a buffer does not depend on
                            // finite non-zero float literal bits.
                        } else if intr == IntrinsicId::WriteViaMove
                            && args.len() == 2
                            && arg_idx == 1
                            && is_all_float_val(a)
                        {
                            // Writing pure-float value (e.g. `Complex<f64>`) into a `Vec` slot.
                        } else if !is_all_float_val(a) {
                            marks.mark_scalar_and_ptr(a);
                        }
                    }
                    if intr == IntrinsicId::CopyNonOverlapping && args.len() == 3 {
                        marks.mark_str(args[2]);
                    } else if !(intr == IntrinsicId::WriteViaMove && args.len() == 2) {
                        for &a in args {
                            marks.mark_str(a);
                        }
                    }
                }
                OpKind::Host { args, .. } => {
                    for &a in args {
                        marks.mark_scalar_and_ptr(a);
                        marks.mark_str(a);
                    }
                }
                OpKind::NativeMap(m) => {
                    m.action.for_each_use(|u| {
                        marks.mark_scalar_and_ptr(u);
                        marks.mark_str(u);
                    });
                }
                OpKind::NativeRc(rc) => {
                    rc.for_each_use(|u| {
                        marks.mark_scalar_and_ptr(u);
                        marks.mark_str(u);
                    });
                }
                OpKind::NativeVec(nv) => {
                    nv.action.for_each_use(|u| {
                        marks.mark_scalar_and_ptr(u);
                        marks.mark_str(u);
                    });
                }
                OpKind::SoaVec(soa) => {
                    soa.action.for_each_use(|u| {
                        marks.mark_scalar_and_ptr(u);
                        marks.mark_str(u);
                    });
                }
                OpKind::Cast { kind, v, from, to } => match kind {
                    CastKind::IntToFloat | CastKind::FloatToInt | CastKind::FloatToFloat => {
                        // Rely on backward propagation from `op.result` if the cast result feeds
                        // any sensitive sink.
                    }
                    CastKind::IntToInt => {
                        let types = &interns.types;
                        let widening_int = matches!(
                            (
                                types.get(types.peeled(*from)).map(|d| &d.kind),
                                types.get(types.peeled(*to)).map(|d| &d.kind),
                            ),
                            (
                                Some(TypeKind::Integer { width: fw, .. }),
                                Some(TypeKind::Integer { width: tw, .. }),
                            ) if *tw >= *fw
                        );
                        if !widening_int {
                            marks.mark_scalar_and_ptr(*v);
                        }
                    }
                    CastKind::PointerCoercion | CastKind::PtrToPtr | CastKind::Subtype => {
                        let to_requires_mut_taint = matches!(
                            interns
                                .types
                                .get(interns.types.peeled(*to))
                                .map(|d| &d.kind),
                            Some(TypeKind::Reference { mutable: true, .. })
                        ) || matches!(
                            interns
                                .types
                                .get(interns.types.peeled(*to))
                                .map(|d| &d.kind),
                            Some(TypeKind::RawPointer {
                                pointee,
                                mutable: true,
                            }) if ptr_pointee_safe_elem(interns, *pointee).is_none()
                        );
                        if to_requires_mut_taint {
                            marks.mark_ptr(*v);
                        }
                    }
                    CastKind::Transmute => {
                        if !is_safe_ptr_transmute(interns, *from, *to) {
                            marks.mark_scalar_and_ptr(*v);
                        }
                    }
                    CastKind::PointerExposeProvenance
                    | CastKind::PointerWithExposedProvenance
                    | CastKind::FnPtrToPtr
                    | CastKind::DynUpcast { .. } => {
                        marks.mark_scalar_and_ptr(*v);
                    }
                },
                OpKind::Assert { cond, msg, .. } => {
                    match msg {
                        AssertMessage::BoundsCheck { .. }
                        | AssertMessage::Overflow { .. }
                        | AssertMessage::OverflowNeg(_) => {
                            // None of the 11 Post-O B1 analyses inspect `Assert::cond` for bounds
                            // or arithmetic overflow checks (`dead_static_once` reader callees
                            // use `ScalarEquivMode::PreserveAll` and never erase scalars).
                        }
                        AssertMessage::DivisionByZero(_)
                        | AssertMessage::RemainderByZero(_)
                        | AssertMessage::ResumedAfterReturn(_)
                        | AssertMessage::ResumedAfterPanic(_)
                        | AssertMessage::ResumedAfterDrop(_)
                        | AssertMessage::MisalignedPointer { .. }
                        | AssertMessage::NullPointer
                        | AssertMessage::NullReference
                        | AssertMessage::InvalidEnum(_) => {
                            marks.mark_scalar(*cond);
                        }
                    }
                }
                OpKind::Repeat { v, .. } | OpKind::SpillWrite { v, .. } => {
                    marks.mark_scalar_and_ptr(*v);
                }
                OpKind::Discriminant(v) => {
                    // Checking a tag / `Option<&T>` null-niche inspects the discriminant value,
                    // not the contents pointed to by an immutable payload reference.
                    marks.mark_scalar(*v);
                }
                OpKind::Deref(v) => {
                    // `val_sens[res] => ptr_sens[v]` is handled in `propagate_back_scalar`; fail
                    // closed if a non-pointer primitive is somehow dereferenced.
                    if is_prim_val(*v) {
                        marks.mark_scalar(*v);
                    }
                }
                OpKind::SliceView { ptr, len } => {
                    marks.mark_scalar(*ptr);
                    marks.mark_scalar(*len);
                    marks.mark_str(*ptr);
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => {
                    if *mutable {
                        if let Root::Value(v) = *root {
                            marks.mark_scalar_and_ptr(v);
                        }
                        for p in path {
                            if let Proj::Index(v) = *p {
                                marks.mark_scalar(v);
                            }
                        }
                    } else if path.iter().any(|p| matches!(p, Proj::Index(_))) {
                        if !is_safe_slice_index_borrow(func, interns, *root, path) {
                            if let Root::Value(v) = *root {
                                marks.mark_scalar_and_ptr(v);
                            }
                            for p in path {
                                if let Proj::Index(v) = *p {
                                    marks.mark_scalar(v);
                                }
                            }
                        }
                    } else {
                        // Immutable `BorrowView` with no `Proj::Index`: `Root::Cell(c)` is tracked
                        // via `val_addr_cell` and `Root::Value(v)` via `val_addr_val`, so any
                        // sensitive `Deref` or escape propagates `ptr_sens` back fail-closed.
                    }
                }
                OpKind::RawView {
                    root,
                    path,
                    mutable,
                } => {
                    if !is_safe_immut_raw_view(func, interns, *root, path, *mutable) {
                        if let Root::Value(v) = *root {
                            marks.mark_scalar_and_ptr(v);
                        }
                        for p in path {
                            if let Proj::Index(v) = *p {
                                marks.mark_scalar(v);
                            }
                        }
                    }
                }
                OpKind::Drop { root, path, .. } => {
                    if let Root::Value(v) = *root {
                        marks.mark_scalar(v);
                    }
                    for p in path {
                        if let Proj::Index(v) = *p {
                            marks.mark_scalar(v);
                        }
                    }
                }
                OpKind::StoreThrough { ptr, v } => {
                    marks.mark_scalar_and_ptr(*ptr);
                    if has_static_taint(*ptr) || !is_all_float_val(*v) {
                        marks.mark_scalar_and_ptr(*v);
                    }
                }
                OpKind::Binary { op: bop, l, r, ty } => {
                    if *bop == BinaryOp::BitAnd {
                        marks.mark_bitand(*l);
                        marks.mark_bitand(*r);
                    }
                    let is_float_div_rem = matches!(bop, BinaryOp::Div | BinaryOp::Rem)
                        && matches!(
                            interns
                                .types
                                .get(interns.types.peeled(*ty))
                                .map(|d| &d.kind),
                            Some(TypeKind::Float(_))
                        );
                    let safe_offset =
                        *bop == BinaryOp::Offset && is_safe_ptr_offset_op(func, interns, op);
                    let safe_arith = is_float_div_rem
                        || safe_offset
                        || matches!(
                            bop,
                            BinaryOp::Add
                                | BinaryOp::AddUnchecked
                                | BinaryOp::AddWithOverflow
                                | BinaryOp::Sub
                                | BinaryOp::SubUnchecked
                                | BinaryOp::SubWithOverflow
                                | BinaryOp::Mul
                                | BinaryOp::MulUnchecked
                                | BinaryOp::MulWithOverflow
                                | BinaryOp::BitXor
                                | BinaryOp::BitOr
                                | BinaryOp::BitAnd
                                | BinaryOp::Shl
                                | BinaryOp::ShlUnchecked
                                | BinaryOp::Shr
                                | BinaryOp::ShrUnchecked
                                | BinaryOp::Eq
                                | BinaryOp::Ne
                                | BinaryOp::Lt
                                | BinaryOp::Le
                                | BinaryOp::Gt
                                | BinaryOp::Ge
                        );
                    if !safe_arith {
                        if *bop == BinaryOp::Offset {
                            marks.mark_scalar(*r);
                        } else {
                            marks.mark_scalar(*l);
                            marks.mark_scalar(*r);
                        }
                    }
                }
                OpKind::Unary { op: uop, v, .. } => {
                    if !matches!(uop, UnaryOp::Neg | UnaryOp::Not | UnaryOp::PtrMetadata) {
                        marks.mark_scalar(*v);
                    }
                }
                OpKind::Aggregate { ty, fields, .. } => {
                    // `match_fresh_chars_aggregate`, `match_encode_utf16_aggregate_with`, and
                    // MIR-inlined `core::fmt::Arguments` consumers inspect `ConstTree::Str` byte
                    // contents/lengths and scalar bounds embedded in these aggregates.
                    let is_str_iter_agg =
                        interns
                            .types
                            .get(interns.types.peeled(*ty))
                            .is_some_and(|d| {
                                matches!(
                                    &d.kind,
                                    TypeKind::Adt {
                                        kind: AdtKind::Struct { name, .. },
                                        ..
                                    } if matches!(
                                        interns.str(*name),
                                        Some("Chars" | "EncodeUtf16" | "Arguments")
                                    )
                                )
                            });
                    if is_str_iter_agg {
                        for &f in fields {
                            marks.mark_str(f);
                            marks.mark_scalar(f);
                        }
                    }
                }
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(_)
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::SpillRead(_)
                | OpKind::VtableEq { .. } => {}
            }
        }
        match &block.term {
            RTerm::Switch { scrut, .. } => {
                marks.mark_scalar(*scrut);
            }
            RTerm::Return(Some(v)) => {
                if is_pure_0arg && !is_all_float_val(*v) {
                    marks.mark_scalar(*v);
                }
                if !is_prim_val(*v) && !is_all_float_val(*v) {
                    marks.mark_scalar_and_ptr(*v);
                }
            }
            RTerm::Throw(Some(v)) => {
                marks.mark_scalar_and_ptr(*v);
            }
            RTerm::Goto(_)
            | RTerm::Invoke { .. }
            | RTerm::Return(None)
            | RTerm::Throw(None)
            | RTerm::Unreachable => {}
        }
    }

    if erase_scalars {
        deps.propagate_back_scalar(
            &mut marks.scalar,
            &mut marks.ptr,
            &mut scalar_cell_sens,
            &mut scalar_cell_ptr_sens,
        );
        deps.propagate_back_scalar(
            &mut marks.bitand,
            &mut bitand_ptr_sens,
            &mut bitand_cell,
            &mut bitand_cell_ptr,
        );
    }
    deps.propagate_back_str(&mut marks.str_s, &mut str_cell_sens);

    let mut hasher = Hasher128::new();
    match scalar_mode {
        ScalarEquivMode::Standard => hasher.write(b"mires.post_o_cache.fn_equiv.v5\0"),
        ScalarEquivMode::DsoStaticAware => hasher.write(b"mires.post_o_cache.fn_equiv_dso.v4\0"),
        ScalarEquivMode::PreserveAll => hasher.write(b"mires.post_o_cache.fn_equiv_str_only.v4\0"),
    }
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&type_table_digest.to_bytes());
    hash_item_metadata(&mut hasher, name, item);
    hash_func_body(
        &mut hasher,
        func,
        interns,
        false,
        false,
        Some(LiteralSensitivity {
            scalar_sensitive: erase_scalars.then_some(marks.scalar.as_slice()),
            bitand_used: erase_scalars.then_some(marks.bitand.as_slice()),
            str_sensitive: &marks.str_s,
            str_erase_mode: StrEraseMode::NonMarker,
        }),
        None,
    );
    hasher.finish()
}

/// Computes the fail-closed React display-text structural equivalence digest for one function.
///
/// Strictly preserves EVERY scalar integer/float/bool/char constant, every empty string, every
/// marker/reserved key string (`""`, `"type"`, `"key"`, `"ref"`, `"props"`, `"length"`,
/// `"displayName"`, `__*`, `mires*`, `react*`, `$$*`, `*__miresRefreshRegister*`), and every
/// string flowing into `ObjLit` even-indexed keys, `PropGet`/`PropSet`/`PropDel` keys,
/// `HostPayload::Extern`/`Block`/`Map`, `OpKind::Host`, `OpKind::Intrinsic`, `OpKind::NativeMap`,
/// `RCallee::Runtime`/`Foreign`, `Assert`, or `Switch`. Only erases pure display-text string
/// literals (preserving `is_ascii()`).
pub(crate) fn compute_react_equiv_hash(
    name: &JsName,
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    type_table_digest: Hash128,
) -> Hash128 {
    let n_vals = func.values.len();
    let n_cells = func.cells.len();
    let deps = BackwardDepGraph::build(func, interns);
    let mut str_sensitive = vec![false; n_vals];
    let mut str_cell_sens = vec![false; n_cells];
    let mut mark_str = |v: ValueId| {
        if let Some(slot) = str_sensitive.get_mut(v.0 as usize) {
            *slot = true;
        }
    };

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    callee.for_each_use(&mut mark_str);
                    if matches!(callee, RCallee::Runtime { .. } | RCallee::Foreign { .. }) {
                        for &a in args {
                            mark_str(a);
                        }
                    } else if matches!(semantic, CallSemantic::Host(_)) {
                        mark_host_call_str_sensitivity(op, args, interns, &mut mark_str);
                    }
                }
                OpKind::Intrinsic { name, args, .. } => {
                    let intr = IntrinsicId::from_interns(interns, *name);
                    if intr == IntrinsicId::CopyNonOverlapping && args.len() == 3 {
                        mark_str(args[2]);
                    } else if !(intr == IntrinsicId::WriteViaMove && args.len() == 2) {
                        for &a in args {
                            mark_str(a);
                        }
                    }
                }
                OpKind::Host { args, .. } => {
                    for &a in args {
                        mark_str(a);
                    }
                }
                OpKind::NativeMap(m) => {
                    m.action.for_each_use(&mut mark_str);
                }
                OpKind::NativeRc(rc) => {
                    rc.for_each_use(&mut mark_str);
                }
                OpKind::NativeVec(nv) => {
                    nv.action.for_each_use(&mut mark_str);
                }
                OpKind::SoaVec(soa) => {
                    soa.action.for_each_use(&mut mark_str);
                }
                OpKind::Assert { cond, .. } => mark_str(*cond),
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellAlloc(_)
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Drop { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::VtableEq { .. } => {}
            }
        }
        if let RTerm::Switch { scrut, .. } = block.term {
            mark_str(scrut);
        }
    }

    // `keyed/slice.rs::const_leaf_key` inspects direct `Const(Str)` / `Const(Reference(Str))`
    // values flowing through `Copy`/`Move` into join-block phi parameters (diamond arm merging).
    // Mark such direct string diamond-arm inputs sensitive without tainting JSX element / `ObjLit`
    // results flowing through memo-scope merge blocks.
    let mut in_edges = vec![0u32; func.blocks.len()];
    for block in &func.blocks {
        block.term.for_each_target(|t| {
            if let Some(slot) = in_edges.get_mut(t.block.0 as usize) {
                *slot = slot.saturating_add(1);
            }
        });
    }
    let has_join = in_edges.iter().any(|&c| c >= 2);
    if has_join {
        let mut copy_src: Vec<Option<ValueId>> = vec![None; n_vals];
        let mut is_str_const = vec![false; n_vals];
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(res) = op.result else { continue };
                let r_idx = res.0 as usize;
                if r_idx >= n_vals {
                    continue;
                }
                match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => copy_src[r_idx] = Some(*s),
                    OpKind::Const(ConstTree::Str(_)) => is_str_const[r_idx] = true,
                    OpKind::Const(ConstTree::Reference(inner)) => {
                        if matches!(inner.as_ref(), ConstTree::Str(_)) {
                            is_str_const[r_idx] = true;
                        }
                    }
                    OpKind::Const(_)
                    | OpKind::Aggregate { .. }
                    | OpKind::Repeat { .. }
                    | OpKind::Field { .. }
                    | OpKind::SetField { .. }
                    | OpKind::Discriminant(_)
                    | OpKind::SetDiscriminant { .. }
                    | OpKind::CellAlloc(_)
                    | OpKind::CellLoad(_)
                    | OpKind::CellStore { .. }
                    | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::SliceView { .. }
                    | OpKind::Deref(_)
                    | OpKind::StoreThrough { .. }
                    | OpKind::Binary { .. }
                    | OpKind::Unary { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Call { .. }
                    | OpKind::Intrinsic { .. }
                    | OpKind::Host { .. }
                    | OpKind::NativeMap(_)
                    | OpKind::NativeRc(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
                    | OpKind::Drop { .. }
                    | OpKind::Assert { .. }
                    | OpKind::SpillRead(_)
                    | OpKind::SpillWrite { .. }
                    | OpKind::VtableEq { .. } => {}
                }
            }
        }
        for block in &func.blocks {
            block.term.for_each_target(|t| {
                if in_edges.get(t.block.0 as usize).copied().unwrap_or(0) < 2 {
                    return;
                }
                for &a in &t.args {
                    let mut cur = a;
                    for _ in 0..8 {
                        let idx = cur.0 as usize;
                        if idx >= n_vals {
                            break;
                        }
                        if is_str_const[idx] {
                            mark_str(cur);
                            break;
                        }
                        let Some(next) = copy_src[idx] else {
                            break;
                        };
                        cur = next;
                    }
                }
            });
        }
    }

    deps.propagate_back_str(&mut str_sensitive, &mut str_cell_sens);

    let mut hasher = Hasher128::new();
    hasher.write(b"mires.post_o_cache.react_fn_equiv.v2\0");
    hasher.write(&exe_fingerprint().to_bytes());
    hasher.write(&type_table_digest.to_bytes());
    hash_item_metadata(&mut hasher, name, item);
    hash_func_body(
        &mut hasher,
        func,
        interns,
        false,
        false,
        Some(LiteralSensitivity {
            scalar_sensitive: None,
            bitand_used: None,
            str_sensitive: &str_sensitive,
            str_erase_mode: StrEraseMode::ReactDisplay,
        }),
        None,
    );
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::item::ItemMap;
    use mires_object::jir::origin::{OriginId, OriginTable};
    use mires_object::jir::types::{IntFacts, JsShape, TypeKind};
    use mires_object::object::Linkage;

    fn mk_basic_interns() -> (Interns, TypeId, TypeId, TypeId, TypeId) {
        let mut interns = Interns::new();
        let t_u32 = TypeId(1);
        let t_f64 = TypeId(2);
        let t_str = TypeId(3);
        let t_ref_str = TypeId(4);
        let mk = |id: TypeId, kind: TypeKind, size: u64, shape: JsShape| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                shape,
                ..JsFacts::plain(id)
            },
        };
        interns.types.insert(mk(
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
        ));
        interns.types.insert(mk(
            t_f64,
            TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            8,
            JsShape::Plain,
        ));
        interns
            .types
            .insert(mk(t_str, TypeKind::Str, 0, JsShape::Plain));
        interns.types.insert(mk(
            t_ref_str,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            8,
            JsShape::Pointer(PointerForm::Str),
        ));
        (interns, t_u32, t_f64, t_str, t_ref_str)
    }

    fn mk_item(name: &str, interns: Arc<Interns>) -> LinkItem {
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::Internal,
            debug_path: format!("crate::{name}"),
            crate_name: "test_crate".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            synthesized: None,
            jir: crate::item::LinkJir::SummaryOnly {
                summary: Arc::new(
                    mires_object::jir::summary::ItemSummary::synthetic_available(
                        JsName::new(name.to_owned()),
                        None,
                    ),
                ),
                linked_interns: Some(interns),
            },
        }
    }

    #[test]
    fn bounded_lru_evicts_oldest_and_respects_clear() {
        let mut lru: BoundedLru<u32, u32> = BoundedLru::new(10);
        lru.insert(1, 100, 4);
        lru.insert(2, 200, 4);
        assert_eq!(lru.len(), 2);
        assert_eq!(lru.total_bytes(), 8);
        // Touch key 1 so key 2 becomes oldest.
        assert_eq!(lru.get(&1), Some(&100));
        // Inserting key 3 (weight 4) must evict key 2, keeping 1 and 3.
        lru.insert(3, 300, 4);
        assert_eq!(lru.len(), 2);
        assert_eq!(lru.get(&2), None);
        assert_eq!(lru.get(&1), Some(&100));
        assert_eq!(lru.get(&3), Some(&300));
        lru.clear();
        assert_eq!(lru.len(), 0);
        assert_eq!(lru.total_bytes(), 0);
    }

    #[test]
    fn equiv_hash_allows_non_sensitive_arith_literal_and_fails_closed_on_switch_or_zero_arg() {
        let (interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("add_lit", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };

        let build_add = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
            b.finish()
        };

        let f42 = build_add(42);
        let f99 = build_add(99);
        let f0 = build_add(0);
        let ex42 = compute_fn_digest(&item.name, &item, &f42, &interns, tt, false);
        let ex99 = compute_fn_digest(&item.name, &item, &f99, &interns, tt, false);
        assert_ne!(ex42, ex99, "exact hashes must differ on literal change");

        let eq42 = compute_non_react_equiv_hash(&item.name, &item, &f42, &interns, tt);
        let eq99 = compute_non_react_equiv_hash(&item.name, &item, &f99, &interns, tt);
        let eq0 = compute_non_react_equiv_hash(&item.name, &item, &f0, &interns, tt);
        assert_eq!(
            eq42, eq99,
            "non-sensitive add literals (>8) must match equiv hash"
        );
        assert_ne!(eq42, eq0, "zero vs nonzero class must never alias");

        // Zero-arg constant return MUST fail closed (checked by heap/isolation/refine.rs).
        let build_zero_arg = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 0,
                        ..AbiSignature::default()
                    },
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            b.finish()
        };
        let z42 = build_zero_arg(42);
        let z99 = build_zero_arg(99);
        assert_ne!(
            compute_non_react_equiv_hash(&item.name, &item, &z42, &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &z99, &interns, tt),
            "0-arg scalar return must fail closed"
        );
    }

    #[test]
    fn equiv_hash_allows_non_marker_str_change_and_fails_closed_on_marker_or_host() {
        let (mut interns, _t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_a = interns.intern_str("hello world");
        let s_b = interns.intern_str("goodbye world");
        let s_utf8 = interns.intern_str("héllo");
        let s_marker = interns.intern_str("__mires_dom_island_dispatch_v1");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("ret_str", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let build_ret_str = |sid: StrId| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 0,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };
        let fa = build_ret_str(s_a);
        let fb = build_ret_str(s_b);
        let fu = build_ret_str(s_utf8);
        let fm = build_ret_str(s_marker);
        assert_eq!(
            compute_non_react_equiv_hash(&item.name, &item, &fa, &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &fb, &interns, tt),
            "non-marker ASCII strings must match equiv hash"
        );
        assert_ne!(
            compute_non_react_equiv_hash(&item.name, &item, &fa, &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &fu, &interns, tt),
            "ASCII vs non-ASCII strings must not alias"
        );
        assert_ne!(
            compute_non_react_equiv_hash(&item.name, &item, &fa, &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &fm, &interns, tt),
            "marker-prefixed strings must fail closed"
        );
    }

    #[test]
    fn post_o_cache_snapshot_and_clear_work() {
        let cache = PostOB1MemCache::new();
        let env = Hash128::of(b"env1");
        let mut exact = BTreeMap::new();
        exact.insert(JsName::new("f".to_owned()), Hash128::of(b"v1"));
        let mut equiv = BTreeMap::new();
        equiv.insert(JsName::new("f".to_owned()), Hash128::of(b"eq1"));
        cache.insert_flat_i64(
            env,
            Arc::new(exact.clone()),
            Arc::new(equiv),
            FlatI64ArrayPlan::default(),
        );
        assert_eq!(cache.flat_i64.len(), 1);
        assert!(cache.probe_flat_i64(env, &exact, |_| None).is_some());

        // Changed exact hash with matching equiv hash hits; mismatched equiv misses.
        let mut exact2 = BTreeMap::new();
        exact2.insert(JsName::new("f".to_owned()), Hash128::of(b"v2"));
        assert!(cache
            .probe_flat_i64(env, &exact2, |_| Some(Hash128::of(b"eq1")))
            .is_some());
        assert!(cache
            .probe_flat_i64(env, &exact2, |_| Some(Hash128::of(b"eq2")))
            .is_none());

        cache.clear();
        assert_eq!(cache.flat_i64.len(), 0);
        assert_eq!(cache.field_effects_opt.len(), 0);
        assert_eq!(cache.field_effects_opt.total_bytes(), 0);
    }

    #[test]
    fn bounded_lru_rejects_oversize_entries() {
        let mut lru: BoundedLru<u32, u32> = BoundedLru::new(8);
        lru.insert(1, 10, 4);
        lru.insert(2, 20, 16);
        assert_eq!(lru.len(), 1);
        assert_eq!(lru.total_bytes(), 4);
        assert_eq!(lru.get(&1), Some(&10));
        assert_eq!(lru.get(&2), None);
    }

    #[test]
    fn equiv_hash_propagates_switch_sensitivity_backwards() {
        let (interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("sw_fn", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 3,
            },
            instantiation: 0,
        };
        let build_switch = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let b_then = b.block();
            let b_else = b.block();
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let scrut = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut,
                    scrut_ty: t_u32,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 1,
                        target: BlockTarget::new(b_then, Vec::new()),
                    }],
                    default: BlockTarget::new(b_else, Vec::new()),
                },
            );
            b.terminate(b_then, RTerm::Return(Some(p)));
            b.terminate(b_else, RTerm::Return(Some(p)));
            b.finish()
        };

        let f42 = build_switch(42);
        let f99 = build_switch(99);
        assert_ne!(
            compute_non_react_equiv_hash(&item.name, &item, &f42, &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &f99, &interns, tt),
            "literal feeding a Switch via Add must propagate sensitivity backwards and fail closed"
        );
    }

    #[test]
    fn stage_fn_digests_update_touched_matches_full_recompute() {
        let (interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let interns = Arc::new(interns);
        let item_a = mk_item("fn_a", Arc::clone(&interns));
        let item_b = mk_item("fn_b", Arc::clone(&interns));
        let mk_fn = |hash: u64, lit: u128| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
            b.finish()
        };
        let table = BTreeMap::from([
            (item_a.name.clone(), item_a.clone()),
            (item_b.name.clone(), item_b.clone()),
        ]);
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (item_a.name.clone(), Ok(mk_fn(1, 10))),
            (item_b.name, Ok(mk_fn(2, 20))),
        ]);
        let mut inc = StageFnDigests::compute(&table, &funcs, None);
        let _ = inc.get_or_compute_all_equiv(&table, &funcs);

        funcs.insert(item_a.name.clone(), Ok(mk_fn(1, 77)));
        let touched = BTreeSet::from([item_a.name]);
        inc.update_touched(&touched, &table, &funcs);

        let mut full = StageFnDigests::compute(&table, &funcs, None);
        assert_eq!(inc.exact, full.exact);
        assert_eq!(inc.raw_id, full.raw_id);
        assert_eq!(
            inc.get_or_compute_all_equiv(&table, &funcs),
            full.get_or_compute_all_equiv(&table, &funcs),
        );
    }

    #[test]
    fn dep_fn_scan_and_native_types_ssa_raw_hashes_fail_closed() {
        let callee_a = JsName::new("callee_a".to_owned());
        let h1 = Hash128::of(b"c1");
        let h2 = Hash128::of(b"c2");
        let cached = CachedDepFnScan {
            value: 123u32,
            dep_callees: vec![(callee_a.clone(), h1)],
        };
        assert!(cached.deps_valid(&BTreeMap::from([(callee_a.clone(), h1)])));
        assert!(!cached.deps_valid(&BTreeMap::from([(callee_a, h2)])));
        assert!(!cached.deps_valid(&BTreeMap::new()));

        let cache = PostOB1MemCache::new();
        let env = Hash128::of(b"nt_env");
        let fn_name = JsName::new("map_insert".to_owned());
        let exact = BTreeMap::from([(fn_name.clone(), Hash128::of(b"ex1"))]);
        let equiv = BTreeMap::from([(fn_name.clone(), Hash128::of(b"eq1"))]);
        let raw1 = BTreeMap::from([(fn_name.clone(), Hash128::of(b"raw1"))]);
        let raw2 = BTreeMap::from([(fn_name.clone(), Hash128::of(b"raw2"))]);

        let (interns, t_u32, ..) = mk_basic_interns();
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(t_u32, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
        let vf: VerifiedFunc<PreAbi> = b
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid identity func");

        let mut outcome = ReprOutcome::default();
        outcome.ssa_bodies.insert(fn_name, vf);
        cache.insert_native_types(
            env,
            Arc::new(exact.clone()),
            Arc::new(equiv),
            |n, _| raw1.get(n).copied(),
            Arc::new(outcome),
        );
        assert!(cache
            .probe_native_types(env, &exact, |n, _| raw1.get(n).copied(), |_| None)
            .is_some());
        assert!(
            cache
                .probe_native_types(env, &exact, |n, _| raw2.get(n).copied(), |_| None)
                .is_none(),
            "native_types snapshot with ssa_bodies must fail closed when binding hash changes"
        );
    }

    #[test]
    fn field_effects_cached_matches_uncached_across_warm_hit_and_edit() {
        let (interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let interns = Arc::new(interns);
        let item = mk_item("pure_fn", Arc::clone(&interns));
        let build = |lit: u128| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 50,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
            b.finish()
        };
        let table = BTreeMap::from([(item.name.clone(), item.clone())]);
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(item.name.clone(), Ok(build(5)))]);
        let live = BTreeSet::from([item.name.clone()]);
        let repr_bodies = BTreeMap::new();
        let cache = PostOB1MemCache::new();

        let d1 = StageFnDigests::compute(&table, &funcs, None);
        let uncached1 =
            crate::analysis::field_effects::analyze(&table, &funcs, &repr_bodies, &live, false);
        let cached1 = crate::analysis::field_effects::analyze_cached(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            false,
            Some(&cache),
            Some(&d1),
        );
        let cached2 = crate::analysis::field_effects::analyze_cached(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            false,
            Some(&cache),
            Some(&d1),
        );
        assert_eq!(uncached1.content_digest(), cached1.content_digest());
        assert_eq!(uncached1.content_digest(), cached2.content_digest());

        funcs.insert(item.name, Ok(build(99)));
        let d2 = StageFnDigests::compute(&table, &funcs, None);
        let uncached3 =
            crate::analysis::field_effects::analyze(&table, &funcs, &repr_bodies, &live, false);
        let cached3 = crate::analysis::field_effects::analyze_cached(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            false,
            Some(&cache),
            Some(&d2),
        );
        assert_eq!(uncached3.content_digest(), cached3.content_digest());
    }

    #[test]
    fn specialized_enum_repr_overlay_changes_types_digest() {
        let (interns_base, t_u32, ..) = mk_basic_interns();
        let mut interns_spec = interns_base.clone();
        interns_spec
            .types
            .set_specialized_enum_repr(t_u32, SpecializedEnumRepr::IntTag { fieldless: true });
        let (canon_a, raw_a) = hash_single_interns(&interns_base, true);
        let (canon_b, raw_b) = hash_single_interns(&interns_spec, true);
        assert_ne!(
            canon_a, canon_b,
            "TypeTable specialized_enum_repr overlay must affect canonical digest"
        );
        assert_ne!(
            raw_a, raw_b,
            "TypeTable specialized_enum_repr overlay must affect raw digest"
        );
    }

    #[test]
    fn carrier_policy_hash_distinguishes_widened_policies() {
        let hash_one = |p: CarrierPolicy| {
            let mut h = Hasher128::new();
            hash_carrier_policy(&mut h, p);
            h.finish()
        };
        let base = hash_one(CarrierPolicy::BASELINE);
        let with_box = hash_one(CarrierPolicy::BASELINE.with(Carrier::NativeBox));
        let with_map = hash_one(CarrierPolicy::BASELINE.with(Carrier::NativeMap));
        let with_rc = hash_one(CarrierPolicy::BASELINE.with(Carrier::NativeRc));
        let with_vec = hash_one(CarrierPolicy::BASELINE.with(Carrier::NativeVec));
        let with_soa = hash_one(CarrierPolicy::BASELINE.with(Carrier::SoaVec));
        let with_fmt = hash_one(CarrierPolicy::BASELINE.with(Carrier::FmtKernel));
        let unique = BTreeSet::from([
            base, with_box, with_map, with_rc, with_vec, with_soa, with_fmt,
        ]);
        assert_eq!(unique.len(), 7);
    }

    fn mk_item_with_semantic(
        name: &str,
        interns: Arc<Interns>,
        semantic: BodySemantic,
        t_u32: TypeId,
    ) -> LinkItem {
        let mut item = mk_item(name, Arc::clone(&interns));
        let path_id = StrId(0);
        let body = Body::Function(mires_object::jir::semantic::FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 77,
                },
                instantiation: 0,
            },
            semantic,
            signature: Signature {
                arguments: vec![t_u32],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::from(vec![
                mires_object::jir::semantic::BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: mires_object::jir::semantic::Terminator::Return,
                },
            ]),
        });
        let summary =
            mires_object::jir::summary::ItemSummary::synthetic_available(item.name.clone(), None);
        item.jir =
            crate::item::LinkJir::from_decoded(summary, body, OriginTable::empty(path_id), interns);
        item
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers 0-arg arith, loop phi hash accumulator, ordinary call arg, and BitAnd > 63 equivalence"
    )]
    fn non_react_equiv_hash_matches_relaxed_integer_literals() {
        let (mut interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let s_user_callee = interns.intern_str("user_helper_fn");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("bench_fn", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            instantiation: 0,
        };

        // 1. 0-arg non-trivial function arithmetic (`x.wrapping_mul(131)` vs `137`).
        let build_zero_arg_mul = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let a = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 100,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let prod = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: a,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(prod)));
            b.finish()
        };
        assert_eq!(
            compute_non_react_equiv_hash(&item.name, &item, &build_zero_arg_mul(131), &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &build_zero_arg_mul(137), &interns, tt),
            "0-arg non-trivial arithmetic literal must match non-react equiv hash"
        );

        // 2. Loop-carried phi hash accumulator (`0x811c_9dc5` vs `0x811c_9dc7` via BitXor/Mul + Goto).
        let build_fnv_loop = |seed: u128, prime: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let n = b.param(t_u32, OriginId(0));
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let init_h = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: seed,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let zero = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget::new(hdr, vec![init_h, zero])),
            );
            let h_phi = b.block_param(hdr, t_u32, OriginId(0));
            let i_phi = b.block_param(hdr, t_u32, OriginId(0));
            let cmp = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i_phi,
                    r: n,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cmp,
                    scrut_ty: t_u32,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 0,
                        target: BlockTarget::new(exit, vec![h_phi]),
                    }],
                    default: BlockTarget::new(body, Vec::new()),
                },
            );
            let xored = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::BitXor,
                    l: h_phi,
                    r: i_phi,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let p_lit = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: prime,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let h_next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: xored,
                    r: p_lit,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let one = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let i_next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i_phi,
                    r: one,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget::new(hdr, vec![h_next, i_next])),
            );
            let h_out = b.block_param(exit, t_u32, OriginId(0));
            b.terminate(exit, RTerm::Return(Some(h_out)));
            b.finish()
        };
        assert_eq!(
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_fnv_loop(0x811c_9dc5, 0x0100_0193),
                &interns,
                tt
            ),
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_fnv_loop(0x811c_9dc7, 0x0100_0195),
                &interns,
                tt
            ),
            "loop-carried phi hash accumulator through BitXor/Mul/Goto must match equiv hash"
        );

        // 3. Ordinary direct user call integer arg (`17` vs `19`, > 8, BodySemantic::Ordinary).
        let build_ordinary_call = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 202,
                            },
                            instantiation: 0,
                        },
                        link_name: s_user_callee,
                    },
                    args: vec![c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        let ord_callee = mk_item_with_semantic(
            "user_helper_fn",
            Arc::clone(&interns),
            BodySemantic::Ordinary,
            t_u32,
        );
        let ord_table = BTreeMap::from([(ord_callee.name.clone(), ord_callee)]);
        assert_eq!(
            compute_non_react_equiv_hash_with_table(
                &item.name,
                &item,
                &build_ordinary_call(17),
                &interns,
                tt,
                Some(&ord_table),
            ),
            compute_non_react_equiv_hash_with_table(
                &item.name,
                &item,
                &build_ordinary_call(19),
                &interns,
                tt,
                Some(&ord_table),
            ),
            "ordinary direct user call arg (>8) must match non-react equiv hash"
        );

        // 4. BitAnd with mask > 63 (`0xff` vs `0xfe`).
        let build_bitand = |mask: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: mask,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_eq!(
            compute_non_react_equiv_hash(&item.name, &item, &build_bitand(0xff), &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &build_bitand(0xfe), &interns, tt),
            "BitAnd mask > 63 must match non-react equiv hash"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies fail-closed behavior across all sensitive integer consumers and boundary classes"
    )]
    fn non_react_equiv_hash_fails_closed_on_sensitive_integer_consumers() {
        let (mut interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let t_bool = TypeId(10);
        let t_u64 = TypeId(11);
        let t_arr = TypeId(12);
        let t_tup = TypeId(13);
        let t_ref_u32 = TypeId(14);
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u64,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W64,
                }),
                ..JsFacts::plain(t_u64)
            },
        });
        interns.types.insert(TypeDescriptor {
            id: t_arr,
            name: None,
            kind: TypeKind::Array {
                element: t_u32,
                length: 64,
            },
            layout: LayoutFacts::sized(256, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_arr),
        });
        interns.types.insert(TypeDescriptor {
            id: t_tup,
            name: None,
            kind: TypeKind::Tuple(vec![t_u32]),
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_tup),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_u32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(t_ref_u32),
        });
        let s_std_callee = interns.intern_str("std_callee");
        let s_intr = interns.intern_str("ctlz");
        let s_host = interns.intern_str("host_op");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("sens_fn", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 301,
            },
            instantiation: 0,
        };
        let eq = |f: &Func| compute_non_react_equiv_hash(&item.name, &item, f, &interns, tt);

        // 1. Switch through loop phi (`Goto` block param).
        let build_phi_switch = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let join = b.block();
            let b1 = b.block();
            let b2 = b.block();
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget::new(join, vec![c])),
            );
            let phi = b.block_param(join, t_u32, OriginId(0));
            b.terminate(
                join,
                RTerm::Switch {
                    scrut: phi,
                    scrut_ty: t_u32,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 1,
                        target: BlockTarget::new(b1, Vec::new()),
                    }],
                    default: BlockTarget::new(b2, Vec::new()),
                },
            );
            b.terminate(b1, RTerm::Return(Some(p)));
            b.terminate(b2, RTerm::Return(Some(p)));
            b.finish()
        };
        assert_ne!(eq(&build_phi_switch(42)), eq(&build_phi_switch(99)));

        // 2. Switch through CellStore -> CellLoad.
        let build_cell_switch = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let b1 = b.block();
            let b2 = b.block();
            let cell = b.cell(t_u32, false, OriginId(0));
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: c },
                OriginId(0),
            );
            let loaded = b.op(
                FuncBuilder::ENTRY,
                OpKind::CellLoad(cell),
                t_u32,
                OriginId(0),
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: loaded,
                    scrut_ty: t_u32,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 1,
                        target: BlockTarget::new(b1, Vec::new()),
                    }],
                    default: BlockTarget::new(b2, Vec::new()),
                },
            );
            b.terminate(b1, RTerm::Return(Some(p)));
            b.terminate(b2, RTerm::Return(Some(p)));
            b.finish()
        };
        assert_ne!(eq(&build_cell_switch(42)), eq(&build_cell_switch(99)));

        // 3. Switch through Aggregate -> Field.
        let build_agg_switch = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let b1 = b.block();
            let b2 = b.block();
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let agg = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_tup,
                    variant: 0,
                    active_field: None,
                    fields: vec![c],
                },
                t_tup,
                OriginId(0),
            );
            let fld = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: agg,
                    variant: None,
                    field: 0,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: fld,
                    scrut_ty: t_u32,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 1,
                        target: BlockTarget::new(b1, Vec::new()),
                    }],
                    default: BlockTarget::new(b2, Vec::new()),
                },
            );
            b.terminate(b1, RTerm::Return(Some(p)));
            b.terminate(b2, RTerm::Return(Some(p)));
            b.finish()
        };
        assert_ne!(eq(&build_agg_switch(42)), eq(&build_agg_switch(99)));

        // 4. Narrowing Cast, IntToPtr Cast, Widening Cast -> Switch, Proj::Index, SliceView,
        //    Repeat, Assert, Intrinsic, Host.
        let build_narrow_cast = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W64,
                }),
                t_u64,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: c,
                    from: t_u64,
                    to: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(eq(&build_narrow_cast(42)), eq(&build_narrow_cast(99)));

        let build_wide_cast_to_switch = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let b1 = b.block();
            let b2 = b.block();
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let wide = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: c,
                    from: t_u32,
                    to: t_u64,
                },
                t_u64,
                OriginId(0),
            );
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: wide,
                    scrut_ty: t_u64,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 1,
                        target: BlockTarget::new(b1, Vec::new()),
                    }],
                    default: BlockTarget::new(b2, Vec::new()),
                },
            );
            b.terminate(b1, RTerm::Return(Some(p)));
            b.terminate(b2, RTerm::Return(Some(p)));
            b.finish()
        };
        assert_ne!(
            eq(&build_wide_cast_to_switch(42)),
            eq(&build_wide_cast_to_switch(99))
        );

        let build_index = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_arr],
                    result: t_ref_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let arr = b.param(t_arr, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let bv = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: vec![Proj::Index(c)],
                    mutable: false,
                },
                t_ref_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bv)));
            b.finish()
        };
        assert_ne!(eq(&build_index(12)), eq(&build_index(15)));

        let build_slice_view = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ref_u32],
                    result: t_ref_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let ptr = b.param(t_ref_u32, OriginId(0));
            let len = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let sv = b.op(
                FuncBuilder::ENTRY,
                OpKind::SliceView { ptr, len },
                t_ref_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sv)));
            b.finish()
        };
        assert_ne!(eq(&build_slice_view(12)), eq(&build_slice_view(15)));

        let build_repeat = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_arr,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let rep = b.op(
                FuncBuilder::ENTRY,
                OpKind::Repeat { v: c, count: 64 },
                t_arr,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(rep)));
            b.finish()
        };
        assert_ne!(eq(&build_repeat(42)), eq(&build_repeat(99)));

        let build_assert = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let cond = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: p,
                    r: c,
                    ty: t_bool,
                },
                t_bool,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Assert {
                    cond,
                    expected: true,
                    msg: AssertMessage::DivisionByZero(c),
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
            b.finish()
        };
        assert_ne!(eq(&build_assert(42)), eq(&build_assert(99)));

        let build_intrinsic = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_intr,
                    types: Vec::new(),
                    args: vec![c],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(eq(&build_intrinsic(42)), eq(&build_intrinsic(99)));

        let build_host = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_host,
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: 303,
                        },
                        helpers: Vec::new(),
                    },
                    args: vec![c],
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(eq(&build_host(42)), eq(&build_host(99)));

        // 5. StandardOperation call arg AND Ordinary call to BodySemantic::Standard callee.
        let build_call = |lit: u128, semantic: CallSemantic| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 302,
                            },
                            instantiation: 0,
                        },
                        link_name: s_std_callee,
                    },
                    args: vec![c],
                    track_caller: CallerLocation::None,
                    semantic,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(
            eq(&build_call(
                17,
                CallSemantic::Standard(
                    mires_object::jir::semantic::StandardOperation::VecWithCapacity
                )
            )),
            eq(&build_call(
                19,
                CallSemantic::Standard(
                    mires_object::jir::semantic::StandardOperation::VecWithCapacity
                )
            )),
            "StandardOperation call arg must fail closed"
        );
        let std_item = mk_item_with_semantic(
            "std_callee",
            Arc::clone(&interns),
            BodySemantic::Standard(mires_object::jir::semantic::StandardOperation::VecWithCapacity),
            t_u32,
        );
        let std_table = BTreeMap::from([(std_item.name.clone(), std_item)]);
        assert_ne!(
            compute_non_react_equiv_hash_with_table(
                &item.name,
                &item,
                &build_call(17, CallSemantic::Ordinary),
                &interns,
                tt,
                Some(&std_table),
            ),
            compute_non_react_equiv_hash_with_table(
                &item.name,
                &item,
                &build_call(19, CallSemantic::Ordinary),
                &interns,
                tt,
                Some(&std_table),
            ),
            "Ordinary call whose table callee has BodySemantic::Standard must fail closed"
        );

        // 6. Small constants 0..=8, sentinel u32::MAX, and BitAnd <= 63.
        let build_add_1arg = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
            b.finish()
        };
        assert_ne!(eq(&build_add_1arg(0)), eq(&build_add_1arg(1)));
        assert_ne!(eq(&build_add_1arg(4)), eq(&build_add_1arg(5)));
        assert_ne!(eq(&build_add_1arg(8)), eq(&build_add_1arg(9)));
        assert_ne!(
            eq(&build_add_1arg(u128::from(u32::MAX))),
            eq(&build_add_1arg(131)),
            "sentinel all-ones bits must fail closed"
        );

        let build_bitand = |mask: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: mask,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(eq(&build_bitand(15)), eq(&build_bitand(31)));
        assert_ne!(eq(&build_bitand(32)), eq(&build_bitand(128)));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies React display-text equivalence positive path and all fail-closed boundaries"
    )]
    fn react_equiv_hash_matches_display_text_and_fails_closed_on_keys_diamonds_and_scalars() {
        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_erase = interns.intern_str("mires.host.erase");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_propset = interns.intern_str("mires.host.propset");
        let s_k_children = interns.intern_str("children");
        let s_k_class = interns.intern_str("className");
        let s_txt1 = interns.intern_str("Compile Rust to native ESM");
        let s_txt2 = interns.intern_str("Compile Rust to native ESM (v2)");
        let s_utf8 = interns.intern_str("Compile Rust -> ESM 🚀");
        let s_empty = interns.intern_str("");
        let s_key_res = interns.intern_str("key");
        let s_marker = interns.intern_str("__mires_dom_island_dispatch_v1");
        let ext_bytes = interns.intern_bytes(b"extern_sym");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("react_comp", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 401,
            },
            instantiation: 0,
        };
        let mk_host = |sec: StrId, h: u64| {
            CallSemantic::Host(HostPayload::Marker {
                section: sec,
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: h,
                },
                helpers: Vec::new(),
            })
        };
        let req = |f: &Func| compute_react_equiv_hash(&item.name, &item, f, &interns, tt);

        // 1. Positive: display text through Erase -> ObjLit odd value -> SlotSet -> merge phi.
        let build_display_memo = |text_sid: StrId, key_sid: StrId, slot_idx: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32, t_ref_str],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let cond = b.param(t_u32, OriginId(0));
            let cache_arr = b.param(t_ref_str, OriginId(0));
            let miss = b.block();
            let hit = b.block();
            let merge = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: t_u32,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 0,
                        target: BlockTarget::new(hit, Vec::new()),
                    }],
                    default: BlockTarget::new(miss, Vec::new()),
                },
            );
            let txt = b.op(
                miss,
                OpKind::Const(ConstTree::Str(text_sid)),
                t_ref_str,
                OriginId(0),
            );
            let erased = b.op(
                miss,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_erase,
                    },
                    args: vec![txt],
                    track_caller: CallerLocation::None,
                    semantic: mk_host(s_erase, 1),
                },
                t_ref_str,
                OriginId(0),
            );
            let k = b.op(
                miss,
                OpKind::Const(ConstTree::Str(key_sid)),
                t_ref_str,
                OriginId(0),
            );
            let obj = b.op(
                miss,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_objlit,
                    },
                    args: vec![k, erased],
                    track_caller: CallerLocation::None,
                    semantic: mk_host(s_objlit, 2),
                },
                t_ref_str,
                OriginId(0),
            );
            let idx = b.op(
                miss,
                OpKind::Const(ConstTree::Scalar {
                    bits: slot_idx,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.effect(
                miss,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_slotset,
                    },
                    args: vec![cache_arr, idx, obj],
                    track_caller: CallerLocation::None,
                    semantic: mk_host(s_slotset, 3),
                },
                OriginId(0),
            );
            b.terminate(miss, RTerm::Goto(BlockTarget::new(merge, vec![obj])));
            b.terminate(hit, RTerm::Goto(BlockTarget::new(merge, vec![cache_arr])));
            let out = b.block_param(merge, t_ref_str, OriginId(0));
            b.terminate(merge, RTerm::Return(Some(out)));
            b.finish()
        };

        assert_eq!(
            req(&build_display_memo(s_txt1, s_k_children, 0)),
            req(&build_display_memo(s_txt2, s_k_children, 0)),
            "pure ASCII display text through Erase/ObjLit-value/SlotSet/merge-phi must match"
        );
        assert_ne!(
            req(&build_display_memo(s_txt1, s_k_children, 0)),
            req(&build_display_memo(s_txt1, s_k_class, 0)),
            "ObjLit even-indexed property key must fail closed"
        );
        assert_ne!(
            req(&build_display_memo(s_txt1, s_k_children, 0)),
            req(&build_display_memo(s_utf8, s_k_children, 0)),
            "ASCII vs non-ASCII display text must fail closed"
        );
        assert_ne!(
            req(&build_display_memo(s_txt1, s_k_children, 0)),
            req(&build_display_memo(s_empty, s_k_children, 0)),
            "empty string must fail closed"
        );
        assert_ne!(
            req(&build_display_memo(s_txt1, s_k_children, 0)),
            req(&build_display_memo(s_key_res, s_k_children, 0)),
            "reserved key string must fail closed"
        );
        assert_ne!(
            req(&build_display_memo(s_txt1, s_k_children, 0)),
            req(&build_display_memo(s_marker, s_k_children, 0)),
            "marker-prefixed string must fail closed"
        );
        assert_ne!(
            req(&build_display_memo(s_txt1, s_k_children, 42)),
            req(&build_display_memo(s_txt1, s_k_children, 99)),
            "react_equiv must NEVER erase scalar integer constants"
        );

        // 2. PropGet / PropSet key and Extern arg fail closed.
        let build_prop_access = |sec: StrId, key_sid: StrId, val_sid: Option<StrId>| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let obj = b.param(t_ref_str, OriginId(0));
            let k = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(key_sid)),
                t_ref_str,
                OriginId(0),
            );
            let mut args = vec![obj, k];
            if let Some(vs) = val_sid {
                let v = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Str(vs)),
                    t_ref_str,
                    OriginId(0),
                );
                args.push(v);
            }
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: sec,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: mk_host(sec, 10),
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(
            req(&build_prop_access(s_propget, s_k_children, None)),
            req(&build_prop_access(s_propget, s_k_class, None)),
            "PropGet key must fail closed"
        );
        assert_ne!(
            req(&build_prop_access(s_propset, s_k_children, Some(s_txt1))),
            req(&build_prop_access(s_propset, s_k_class, Some(s_txt1))),
            "PropSet key must fail closed"
        );
        assert_eq!(
            req(&build_prop_access(s_propset, s_k_children, Some(s_txt1))),
            req(&build_prop_access(s_propset, s_k_children, Some(s_txt2))),
            "PropSet value display string matches when key is unchanged"
        );

        let build_extern = |arg_sid: StrId| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let a = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(arg_sid)),
                t_ref_str,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_k_children,
                    },
                    args: vec![a],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(
            req(&build_extern(s_txt1)),
            req(&build_extern(s_txt2)),
            "HostPayload::Extern string arg must fail closed"
        );

        // 3. Direct Const(Str) diamond join-block phi (`keyed/slice.rs::const_leaf_key`) fails closed.
        let build_str_diamond = |arm_b: StrId| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let cond = b.param(t_u32, OriginId(0));
            let b_a = b.block();
            let b_b = b.block();
            let join = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: t_u32,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 0,
                        target: BlockTarget::new(b_a, Vec::new()),
                    }],
                    default: BlockTarget::new(b_b, Vec::new()),
                },
            );
            let sa = b.op(
                b_a,
                OpKind::Const(ConstTree::Str(s_txt1)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(b_a, RTerm::Goto(BlockTarget::new(join, vec![sa])));
            let sb = b.op(
                b_b,
                OpKind::Const(ConstTree::Str(arm_b)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(b_b, RTerm::Goto(BlockTarget::new(join, vec![sb])));
            let out = b.block_param(join, t_ref_str, OriginId(0));
            b.terminate(join, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(
            req(&build_str_diamond(s_txt2)),
            req(&build_str_diamond(s_txt1)),
            "direct Const(Str) flowing into join-block diamond phi must fail closed"
        );
    }

    #[test]
    fn stage_fn_digests_without_raw_and_add_or_update_match_full_compute() {
        let (interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let interns = Arc::new(interns);
        let item_a = mk_item("fn_a", Arc::clone(&interns));
        let item_b = mk_item("fn_b", Arc::clone(&interns));
        let mk_fn = |hash: u64, lit: u128| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
            b.finish()
        };

        let mut table = BTreeMap::from([(item_a.name.clone(), item_a.clone())]);
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(item_a.name.clone(), Ok(mk_fn(1, 10)))]);

        let no_raw = StageFnDigests::compute_without_raw(&table, &funcs, None);
        let full1 = StageFnDigests::compute(&table, &funcs, None);
        assert_eq!(no_raw.exact, full1.exact);
        assert_eq!(no_raw.non_fn_digest, full1.non_fn_digest);
        assert_eq!(
            no_raw.compute_raw_for_fn(&item_a.name, &table, &funcs),
            full1.raw_of(&item_a.name),
            "lazy compute_raw_for_fn must match eager compute raw_id"
        );

        let mut inc = StageFnDigests::compute(&table, &funcs, None);
        table.insert(item_b.name.clone(), item_b.clone());
        funcs.insert(item_b.name.clone(), Ok(mk_fn(2, 20)));
        let added = BTreeSet::from([item_b.name]);
        inc.add_or_update_items(&added, &table, &funcs, true);

        let mut full2 = StageFnDigests::compute(&table, &funcs, None);
        assert_eq!(inc.exact, full2.exact);
        assert_eq!(inc.raw_id, full2.raw_id);
        assert_eq!(inc.non_fn_digest, full2.non_fn_digest);
        assert_eq!(
            inc.get_or_compute_all_equiv(&table, &funcs),
            full2.get_or_compute_all_equiv(&table, &funcs),
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies subset Interns invariance, nested/spec fail-closed detection, and universe conflict fail-closed"
    )]
    fn subset_interns_preserve_digests_and_reachable_or_conflicting_mutations_fail_closed() {
        let (mut interns_b, t_u32, t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_inner = interns_b.intern_str("Inner");
        let s_outer = interns_b.intern_str("Outer");
        let s_val = interns_b.intern_str("val");
        let s_inner_f = interns_b.intern_str("inner");
        let s_none = interns_b.intern_str("None");
        let s_some = interns_b.intern_str("Some");
        let s_f0 = interns_b.intern_str("_0");
        let s_txt = interns_b.intern_str("hello world");

        let t_inner = TypeId(20);
        let t_outer = TypeId(21);
        let t_opt_inner = TypeId(22);

        interns_b.types.insert(TypeDescriptor {
            id: t_inner,
            name: Some(s_inner),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_inner,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_inner),
        });
        interns_b.types.insert(TypeDescriptor {
            id: t_outer,
            name: Some(s_outer),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 21,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner_f),
                        ty: t_opt_inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_outer),
        });
        interns_b.types.insert(TypeDescriptor {
            id: t_opt_inner,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 22,
                },
                args: vec![t_inner],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: s_none,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: s_some,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: t_inner,
                                    offset: 0,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_opt_inner),
        });
        interns_b.types.set_specialized_enum_repr(
            t_opt_inner,
            SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            },
        );

        // `Interns_A` is a strict superset of `Interns_B` with extra unrelated types & strings
        // (matching `keep_set` retaining merged `Interns_A` while `work_set` gets fresh `Interns_B`).
        let mut interns_a = interns_b.clone();
        let s_extra = interns_a.intern_str("UnrelatedCalleeType");
        let t_extra = TypeId(999);
        interns_a.types.insert(TypeDescriptor {
            id: t_extra,
            name: Some(s_extra),
            kind: TypeKind::Tuple(vec![t_f64, t_f64]),
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(t_extra),
        });

        let mk_outer_fn = |hash: u64, str_id: StrId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_outer],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let _p = b.param(t_outer, OriginId(0));
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(str_id)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };

        let mk_static_item = |name: &str, ins: Arc<Interns>| {
            let mut item = mk_item(name, Arc::clone(&ins));
            item.kind = ItemKind::Static;
            let body = Body::Static(mires_object::jir::semantic::StaticBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 500,
                    },
                    instantiation: 0,
                },
                ty: t_u32,
                init: ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                },
                mutable: false,
            });
            item.jir = crate::item::LinkJir::Decoded {
                summary: Arc::new(
                    mires_object::jir::summary::ItemSummary::synthetic_available(
                        JsName::new(name.to_owned()),
                        None,
                    ),
                ),
                object: None,
                linked_interns: Some(ins),
                body: Box::new(body),
                origins: None,
            };
            item
        };

        let arc_a = Arc::new(interns_a);
        let arc_b = Arc::new(interns_b.clone());
        let f_keep = mk_outer_fn(1, s_txt);
        let f_work = mk_outer_fn(2, s_txt);
        let n_keep = JsName::new("keep_fn".to_owned());
        let n_work = JsName::new("work_fn".to_owned());
        let n_stat = JsName::new("stat_u32".to_owned());
        let live = BTreeSet::from([n_keep.clone(), n_work.clone(), n_stat.clone()]);

        // Cold layout: every item uses `Interns_A`.
        let table_cold = BTreeMap::from([
            (n_keep.clone(), mk_item("keep_fn", Arc::clone(&arc_a))),
            (n_work.clone(), mk_item("work_fn", Arc::clone(&arc_a))),
            (
                n_stat.clone(),
                mk_static_item("stat_u32", Arc::clone(&arc_a)),
            ),
        ]);
        let funcs_cold: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (n_keep.clone(), Ok(f_keep)),
            (n_work.clone(), Ok(f_work.clone())),
        ]);

        // Warm partial-hit layout: `keep_fn` keeps `Interns_A`, `work_fn` & `stat_u32` get `Interns_B ⊆ Interns_A`.
        let table_split = BTreeMap::from([
            (n_keep.clone(), mk_item("keep_fn", Arc::clone(&arc_a))),
            (n_work.clone(), mk_item("work_fn", Arc::clone(&arc_b))),
            (
                n_stat.clone(),
                mk_static_item("stat_u32", Arc::clone(&arc_b)),
            ),
        ]);
        let funcs_split = funcs_cold.clone();

        let mut d_cold = StageFnDigests::compute(&table_cold, &funcs_cold, None);
        let mut d_split = StageFnDigests::compute(&table_split, &funcs_split, None);

        assert_eq!(
            d_cold.exact, d_split.exact,
            "subset Interns_B ⊆ Interns_A must produce identical exact hashes"
        );
        assert_eq!(
            d_cold.non_fn_digest, d_split.non_fn_digest,
            "subset Interns_B ⊆ Interns_A must produce identical non_fn_digest"
        );
        assert_eq!(
            d_cold.universes_digest(&live),
            d_split.universes_digest(&live),
            "deduplicated union universes_digest must match when Interns_B ⊆ Interns_A"
        );
        assert_eq!(
            d_cold.all_universes_digest(),
            d_split.all_universes_digest(),
            "all_universes_digest must match when Interns_B ⊆ Interns_A"
        );
        assert_eq!(
            d_cold.get_or_compute_all_equiv(&table_cold, &funcs_cold),
            d_split.get_or_compute_all_equiv(&table_split, &funcs_split),
            "non_react_equiv must match across Interns_B ⊆ Interns_A"
        );
        assert_eq!(
            d_cold.program_react_equiv_digest(
                &live,
                &table_cold,
                &funcs_cold,
                None,
                &BTreeMap::new()
            ),
            d_split.program_react_equiv_digest(
                &live,
                &table_split,
                &funcs_split,
                None,
                &BTreeMap::new()
            ),
            "program_react_equiv_digest must match across Interns_B ⊆ Interns_A"
        );
        // Verify single-function override matches bulk `StageFnDigests::compute` bit-for-bit.
        let ov = compute_react_fn_override(&n_work, &table_split[&n_work], &f_work, &arc_b);
        assert_eq!(ov.exact, d_split.exact_of(&n_work).unwrap());
        assert_eq!(ov.raw, d_split.raw_of(&n_work));
        assert_eq!(ov.local_raw, d_split.local_raw_of(&n_work).unwrap());
        assert_eq!(ov.tt_canon, d_split.type_table_by_fn[&n_work]);
        let ov_local =
            compute_react_fn_override_local(&n_work, &table_split[&n_work], &f_work, &arc_b);
        assert_eq!(ov_local.exact, ov.exact);
        assert_eq!(ov_local.raw, None);
        assert_eq!(ov_local.local_raw, ov.local_raw);
        assert_eq!(ov_local.tt_canon, ov.tt_canon);
        assert_eq!(ov_local.has_erasable_react_str, ov.has_erasable_react_str);

        // Mutating a reachable nested field (`Inner.val: u32 -> f64`) inside `Interns_B` MUST fail closed.
        let mut interns_nested_mut = interns_b.clone();
        let mut rebuilt_types = mires_object::jir::types::TypeTable::new();
        for desc in interns_nested_mut.types.iter() {
            if desc.id == t_inner {
                let mut mutated = desc.clone();
                if let TypeKind::Adt {
                    kind: AdtKind::Struct { fields, .. },
                    ..
                } = &mut mutated.kind
                {
                    fields[mires_object::jir::types::FieldIdx(0)].ty = t_f64;
                }
                rebuilt_types.insert(mutated);
            } else {
                rebuilt_types.insert(desc.clone());
            }
        }
        rebuilt_types.set_specialized_enum_repr(
            t_opt_inner,
            SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            },
        );
        interns_nested_mut.types = rebuilt_types;
        let arc_nested = Arc::new(interns_nested_mut);
        let table_nested = BTreeMap::from([
            (n_keep.clone(), mk_item("keep_fn", Arc::clone(&arc_a))),
            (n_work.clone(), mk_item("work_fn", Arc::clone(&arc_nested))),
            (
                n_stat.clone(),
                mk_static_item("stat_u32", Arc::clone(&arc_a)),
            ),
        ]);
        let mut d_nested = StageFnDigests::compute(&table_nested, &funcs_cold, None);
        assert_ne!(
            d_nested.exact_of(&n_work),
            d_cold.exact_of(&n_work),
            "mutating reachable nested field type must change exact hash"
        );
        assert_ne!(
            d_nested.get_or_compute_all_equiv(&table_nested, &funcs_cold)[&n_work],
            d_cold.get_or_compute_all_equiv(&table_cold, &funcs_cold)[&n_work],
            "mutating reachable nested field type must change non_react_equiv"
        );
        assert_ne!(
            d_nested.program_react_equiv_digest(
                &live,
                &table_nested,
                &funcs_cold,
                None,
                &BTreeMap::new()
            ),
            d_cold.program_react_equiv_digest(
                &live,
                &table_cold,
                &funcs_cold,
                None,
                &BTreeMap::new()
            ),
            "mutating reachable nested field type must change react_equiv"
        );
        // `arc_a` and `arc_nested` disagree on `t_inner` -> conflict MUST fail closed!
        assert_ne!(
            d_nested.universes_digest(&live),
            d_cold.universes_digest(&live),
            "conflicting TypeDescriptor across two universes must fail closed in universes_digest"
        );
        assert_ne!(
            d_nested.all_universes_digest(),
            d_cold.all_universes_digest(),
            "conflicting TypeDescriptor across two universes must fail closed in all_universes_digest"
        );

        // Mutating a reachable `specialized_enum_repr` overlay inside `Interns_B` MUST fail closed.
        let mut interns_spec_mut = interns_b;
        interns_spec_mut.types.set_specialized_enum_repr(
            t_opt_inner,
            SpecializedEnumRepr::IntTag { fieldless: false },
        );
        let arc_spec = Arc::new(interns_spec_mut);
        let table_spec = BTreeMap::from([
            (n_keep, mk_item("keep_fn", Arc::clone(&arc_a))),
            (n_work.clone(), mk_item("work_fn", Arc::clone(&arc_spec))),
            (n_stat, mk_static_item("stat_u32", Arc::clone(&arc_a))),
        ]);
        let d_spec = StageFnDigests::compute(&table_spec, &funcs_cold, None);
        assert_ne!(
            d_spec.exact_of(&n_work),
            d_cold.exact_of(&n_work),
            "mutating reachable specialized_enum_repr must change exact hash"
        );
        assert_ne!(
            d_spec.universes_digest(&live),
            d_cold.universes_digest(&live),
            "conflicting specialized_enum_repr across universes must fail closed"
        );
    }

    #[test]
    fn dead_static_once_and_promote_symbol_once_snapshots_validate_raw_ids_fail_closed() {
        let (interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let interns = Arc::new(interns);
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 601,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item_id,
            Signature {
                arguments: vec![t_u32],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = b.param(t_u32, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
        let vf: VerifiedFunc<PreAbi> = b
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid identity func");

        let cache = PostOB1MemCache::new();
        let env = Hash128::of(b"dso_env");
        let n_mod = JsName::new("mod_fn".to_owned());
        let n_edit = JsName::new("edit_fn".to_owned());
        let exact1 = BTreeMap::from([
            (n_mod.clone(), Hash128::of(b"mod_ex")),
            (n_edit.clone(), Hash128::of(b"edit_ex_1")),
        ]);
        let exact2 = BTreeMap::from([
            (n_mod.clone(), Hash128::of(b"mod_ex")),
            (n_edit.clone(), Hash128::of(b"edit_ex_2")),
        ]);
        let equiv = BTreeMap::from([
            (n_mod.clone(), Hash128::of(b"mod_eq")),
            (n_edit.clone(), Hash128::of(b"edit_eq")),
        ]);
        let lraw1 = Hash128::of(b"lraw1");
        let lraw2 = Hash128::of(b"lraw2");
        let raw1 = Hash128::of(b"raw1");
        let raw2 = Hash128::of(b"raw2");

        let bind1 = Hash128::of(b"bind1");
        let bind2 = Hash128::of(b"bind2");

        // 1. `dead_static_once`: hits on exact & equiv when modified fn's local_raw and output
        //    binding match; misses fail-closed when either shifts.
        cache.insert_dead_static_once(
            env,
            Arc::new(exact1.clone()),
            Arc::new(equiv.clone()),
            CachedDeadStaticOnceResult {
                modified_funcs: BTreeMap::from([(n_mod.clone(), Arc::new(vf.clone()))]),
                touched_input_local_raw_hashes: BTreeMap::from([(n_mod.clone(), lraw1)]),
                touched_output_binding_hashes: BTreeMap::from([(n_mod.clone(), bind1)]),
            },
        );
        assert!(cache
            .probe_dead_static_once(env, &exact1, |_| Some(lraw1), |_, _| Some(bind1), |_| None)
            .is_some());
        assert!(cache
            .probe_dead_static_once(
                env,
                &exact2,
                |_| Some(lraw1),
                |_, _| Some(bind1),
                |_| Some(equiv[&n_edit]),
            )
            .is_some());
        assert!(
            cache
                .probe_dead_static_once(env, &exact1, |_| Some(lraw2), |_, _| Some(bind1), |_| None)
                .is_none(),
            "dead_static_once snapshot must fail closed on local_raw shift"
        );
        assert!(
            cache
                .probe_dead_static_once(env, &exact1, |_| Some(lraw1), |_, _| Some(bind2), |_| None)
                .is_none(),
            "dead_static_once snapshot must fail closed on output interns binding shift"
        );

        // 2. `promote_symbol_once`: hits when validator accepts; misses fail-closed when rejected.
        cache.insert_promote_symbol_once(
            env,
            Arc::new(exact1.clone()),
            Arc::new(equiv.clone()),
            CachedPromoteSymbolOnceResult {
                modified_funcs: BTreeMap::from([(
                    n_mod.clone(),
                    (Arc::new(vf), Some(Arc::clone(&interns)), BTreeSet::new()),
                )]),
                touched_input_local_raw_hashes: BTreeMap::from([(n_mod.clone(), lraw1)]),
                touched_input_raw_hashes: BTreeMap::from([(n_mod.clone(), raw1)]),
                touched_output_binding_hashes: BTreeMap::new(),
            },
        );
        assert!(cache
            .probe_promote_symbol_once(
                env,
                &exact2,
                |entry| entry.touched_input_raw_hashes.get(&n_mod) == Some(&raw1),
                |_| Some(equiv[&n_edit]),
            )
            .is_some());
        assert!(
            cache
                .probe_promote_symbol_once(
                    env,
                    &exact1,
                    |entry| entry.touched_input_raw_hashes.get(&n_mod) == Some(&raw2),
                    |_| None,
                )
                .is_none(),
            "promote_symbol_once snapshot must fail closed on validation mismatch"
        );

        // 3. `func_is_dso_scalar_sensitive`: flags functions referencing a `Static` and leaves
        //    plain display-string functions eligible for DSO equiv matching.
        let mut interns_s = (*interns).clone();
        let s_stat = interns_s.intern_str("MY_STATIC");
        let s_txt = interns_s.intern_str("plain text");
        let f_with_static = {
            let mut fb = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let _st = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(mires_object::jir::semantic::StaticRef {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 9,
                        },
                        link_name: s_stat,
                    }),
                    offset: 0,
                }),
                t_u32,
                OriginId(0),
            );
            let c = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 11,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            fb.finish()
        };
        let f_plain_str = {
            let mut fb = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let s = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(s_txt)),
                t_ref_str,
                OriginId(0),
            );
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            fb.finish()
        };
        assert_eq!(
            dso_scalar_equiv_mode(&f_with_static, &interns_s),
            ScalarEquivMode::DsoStaticAware
        );
        assert_eq!(
            dso_scalar_equiv_mode(&f_plain_str, &interns_s),
            ScalarEquivMode::Standard
        );
    }

    #[test]
    fn droppable_cell_with_display_string_matches_equiv_while_sensitive_cell_fails_closed() {
        let (mut interns, _t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_txt1 = interns.intern_str("Compile Rust to native ESM");
        let s_txt2 = interns.intern_str("Compile Rust to native ESM (v2)");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_val = interns.intern_str("value");
        let s_drop = interns.intern_str("drop_in_place_string");
        let interns = Arc::new(interns);
        let item = mk_item("initial_todos", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 701,
            },
            instantiation: 0,
        };
        let tt = compute_single_closure_digest(&[t_ref_str], &interns);

        // 1. Display string stored into a droppable `Cell` with unwind `Drop` -> matches BOTH
        //    `non_react_equiv` and `react_equiv`.
        let build_droppable_cell = |sid: StrId| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let cell = b.cell(t_ref_str, false, OriginId(0));
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), OriginId(0));
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: s },
                OriginId(0),
            );
            let loaded = b.op(
                FuncBuilder::ENTRY,
                OpKind::CellLoad(cell),
                t_ref_str,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    glue: DropGlue::Direct(mires_object::jir::semantic::DirectItemRef {
                        item: item_id,
                        link_name: s_drop,
                    }),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));
            b.finish()
        };
        let f1 = build_droppable_cell(s_txt1);
        let f2 = build_droppable_cell(s_txt2);
        assert_eq!(
            compute_non_react_equiv_hash(&item.name, &item, &f1, &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &f2, &interns, tt),
            "droppable Cell with display string must match non_react_equiv"
        );
        assert_eq!(
            compute_react_equiv_hash(&item.name, &item, &f1, &interns, tt),
            compute_react_equiv_hash(&item.name, &item, &f2, &interns, tt),
            "droppable Cell with display string must match react_equiv"
        );

        // 2. String stored into a Cell via `StoreThrough` on a mutable `BorrowView`, then loaded
        //    into an `ObjLit` property KEY -> MUST fail closed!
        let build_store_through_key = |sid: StrId| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let cell = b.cell(t_ref_str, false, OriginId(0));
            b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), OriginId(0));
            let ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_ref_str,
                OriginId(0),
            );
            let k = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough { ptr, v: k },
                OriginId(0),
            );
            let loaded_key = b.op(
                FuncBuilder::ENTRY,
                OpKind::CellLoad(cell),
                t_ref_str,
                OriginId(0),
            );
            let val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(s_val)),
                t_ref_str,
                OriginId(0),
            );
            let obj = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_objlit,
                    },
                    args: vec![loaded_key, val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_objlit,
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: 702,
                        },
                        helpers: Vec::new(),
                    }),
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(obj)));
            b.finish()
        };
        assert_ne!(
            compute_react_equiv_hash(
                &item.name,
                &item,
                &build_store_through_key(s_txt1),
                &interns,
                tt,
            ),
            compute_react_equiv_hash(
                &item.name,
                &item,
                &build_store_through_key(s_txt2),
                &interns,
                tt,
            ),
            "StoreThrough into mut-borrowed Cell feeding ObjLit key must fail closed"
        );
    }

    fn test_hash(bytes: &[u8]) -> Hash128 {
        let mut h = Hasher128::new();
        h.write(bytes);
        h.finish()
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies Pre-O, Post-O, Post-ABI, and apply_precomputed cached StageFnDigests bit-identity and fail-closed checks"
    )]
    fn deliverable1_cached_pre_o_post_o_and_post_abi_digests_match_uncached() {
        use crate::plan::abi_flat::{FlatParam, FlatReturnMode, FlatSig, PlannedAbi};
        use crate::plan::names::NamePool;

        let (mut ins_a, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_a1 = ins_a.intern_str("hello part A");
        let ins_a = Arc::new(ins_a);

        let (mut ins_b, _, _, _, _) = mk_basic_interns();
        let s_b1 = ins_b.intern_str("hello part B");
        let ins_b = Arc::new(ins_b);

        let mk_str_fn = |id_hash: u64, sid: StrId, lit: u128| -> Func {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: id_hash,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p0 = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let _sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p0,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };

        let n_a = JsName::new("part_a_fn".to_owned());
        let n_b = JsName::new("part_b_fn".to_owned());
        let n_non_fn = JsName::new("part_a_static".to_owned());

        let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
        table.insert(n_a.clone(), mk_item(n_a.as_str(), Arc::clone(&ins_a)));
        table.insert(n_b.clone(), mk_item(n_b.as_str(), Arc::clone(&ins_b)));
        let mut non_fn_item = mk_item(n_non_fn.as_str(), Arc::clone(&ins_a));
        non_fn_item.kind = ItemKind::Static;
        table.insert(n_non_fn.clone(), non_fn_item);

        let f_a = mk_str_fn(801, s_a1, 7);
        let f_b = mk_str_fn(802, s_b1, 13);
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(n_a.clone(), Ok(f_a));
        funcs.insert(n_b.clone(), Ok(f_b.clone()));

        let live: BTreeSet<JsName> = [n_a.clone(), n_b.clone(), n_non_fn.clone()]
            .into_iter()
            .collect();
        let cache = PostOB1MemCache::new();

        let assert_digests_eq = |lhs: &StageFnDigests, rhs: &StageFnDigests, check_raw: bool| {
            assert_eq!(lhs.exact, rhs.exact, "exact map mismatch");
            assert_eq!(
                lhs.type_table_by_fn, rhs.type_table_by_fn,
                "type_table_by_fn mismatch"
            );
            assert_eq!(
                lhs.erasable_non_react, rhs.erasable_non_react,
                "erasable_non_react mismatch"
            );
            assert_eq!(
                lhs.erasable_react_str, rhs.erasable_react_str,
                "erasable_react_str mismatch"
            );
            assert_eq!(
                lhs.react_memo_markers, rhs.react_memo_markers,
                "react_memo_markers mismatch"
            );
            assert_eq!(
                lhs.non_fn_digest, rhs.non_fn_digest,
                "non_fn_digest mismatch"
            );
            assert_eq!(
                lhs.universes_digest(&live),
                rhs.universes_digest(&live),
                "universes_digest mismatch"
            );
            assert_eq!(
                lhs.all_universes_digest(),
                rhs.all_universes_digest(),
                "all_universes_digest mismatch"
            );
            if check_raw {
                assert_eq!(lhs.raw_id, rhs.raw_id, "raw_id mismatch");
                assert_eq!(lhs.local_raw_id, rhs.local_raw_id, "local_raw_id mismatch");
            }
        };

        // --- 1. Pre-O cached (`compute_pre_o_cached`): cold + warm hit ---
        let mut pre_o_keys = BTreeMap::new();
        pre_o_keys.insert(n_a.clone(), test_hash(b"pre_o_a_v1"));
        pre_o_keys.insert(n_b.clone(), test_hash(b"pre_o_b_v1"));
        let pre_o_keys_slice: Vec<(&JsName, Hash128)> =
            pre_o_keys.iter().map(|(k, &v)| (k, v)).collect();
        let mut trusted_u = BTreeMap::new();
        trusted_u.insert(n_a.clone(), test_hash(b"univ_a_v1"));
        trusted_u.insert(n_non_fn.clone(), test_hash(b"univ_a_v1"));
        trusted_u.insert(n_b.clone(), test_hash(b"univ_b_v1"));

        let uncached_pre = StageFnDigests::compute_without_raw(&table, &funcs, None);
        let cold_pre = StageFnDigests::compute_pre_o_cached(
            &table,
            &funcs,
            &cache,
            &pre_o_keys_slice,
            |n, _| trusted_u.get(n).copied(),
        );
        assert_digests_eq(&cold_pre, &uncached_pre, false);

        let warm_pre = StageFnDigests::compute_pre_o_cached(
            &table,
            &funcs,
            &cache,
            &pre_o_keys_slice,
            |n, _| trusted_u.get(n).copied(),
        );
        assert_digests_eq(&warm_pre, &uncached_pre, false);

        // --- 2. Post-O cached (`compute_post_o_cached`): cold, warm partial hit, Arc::ptr_eq fail-closed ---
        let key_part_a = test_hash(b"part_post_o_a_v1");
        let key_part_b = test_hash(b"part_post_o_b_v1");
        let part_groups = vec![
            (Some(key_part_a), vec![n_a.clone()]),
            (Some(key_part_b), vec![n_b.clone()]),
        ];
        let mut trusted_non_fn = BTreeMap::new();
        trusted_non_fn.insert(n_non_fn, test_hash(b"univ_a_v1"));

        let uncached_post = StageFnDigests::compute(&table, &funcs, None);
        let cold_post = StageFnDigests::compute_post_o_cached(
            &table,
            &funcs,
            &cache,
            &part_groups,
            None,
            |n, _| trusted_non_fn.get(n).copied(),
        );
        assert_digests_eq(&cold_post, &uncached_post, true);

        // Warm hit on `part_a`, miss on edited `part_b` with fresh `Arc<Interns>` B2.
        let mut ins_b2 = (*ins_b).clone();
        let s_b2 = ins_b2.intern_str("hello part B edited");
        let ins_b2 = Arc::new(ins_b2);
        let mut table_v2 = table.clone();
        table_v2.insert(n_b.clone(), mk_item(n_b.as_str(), Arc::clone(&ins_b2)));
        let mut funcs_v2 = funcs.clone();
        funcs_v2.insert(n_b.clone(), Ok(mk_str_fn(802, s_b2, 19)));
        let part_groups_v2 = vec![
            (Some(key_part_a), vec![n_a.clone()]),
            (Some(test_hash(b"part_post_o_b_v2")), vec![n_b.clone()]),
        ];
        let uncached_post_v2 = StageFnDigests::compute(&table_v2, &funcs_v2, None);
        let warm_post_v2 = StageFnDigests::compute_post_o_cached(
            &table_v2,
            &funcs_v2,
            &cache,
            &part_groups_v2,
            None,
            |n, _| trusted_non_fn.get(n).copied(),
        );
        assert_digests_eq(&warm_post_v2, &uncached_post_v2, true);

        // Fail-closed `Arc::ptr_eq`: same `key_part_a`, but swapped `Arc<Interns>` with extra string!
        let mut ins_a_swapped = (*ins_a).clone();
        let _extra = ins_a_swapped.intern_str("extra_cgu_string_churn");
        let ins_a_swapped = Arc::new(ins_a_swapped);
        let mut table_swapped = table.clone();
        table_swapped.insert(
            n_a.clone(),
            mk_item(n_a.as_str(), Arc::clone(&ins_a_swapped)),
        );
        let uncached_swapped = StageFnDigests::compute(&table_swapped, &funcs, None);
        let checked_swapped = StageFnDigests::compute_post_o_cached(
            &table_swapped,
            &funcs,
            &cache,
            &part_groups,
            None,
            |n, _| trusted_non_fn.get(n).copied(),
        );
        assert_ne!(
            checked_swapped.raw_of(&n_a),
            cold_post.raw_of(&n_a),
            "swapped Arc<Interns> must fail closed and reflect new raw_ins"
        );
        assert_digests_eq(&checked_swapped, &uncached_swapped, true);

        // --- 3. Post-ABI incremental transition (`advance_to_post_abi_cached`) ---
        let mut planned = PlannedAbi::default();
        let sig_b = FlatSig::from_parts(
            vec![Some(FlatParam::i64_pair(t_u32))],
            FlatReturnMode::Canonical,
        );
        let n_b_clone = JsName::new("part_b_fn$bs".to_owned());
        let clone_id = ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 802,
            },
            instantiation: 1,
        };
        planned.register_clone_bstr(f_b.item, &n_b, n_b_clone.clone(), clone_id, sig_b);
        let mut pool = NamePool::default();
        let abi_plan = planned.finalize_generated_names(&mut pool);

        let mut table_abi = table.clone();
        table_abi.insert(
            n_b_clone.clone(),
            mk_item(n_b_clone.as_str(), Arc::clone(&ins_b)),
        );
        let mut funcs_abi = funcs.clone();
        let mut f_b_clone = f_b.clone();
        f_b_clone.item = clone_id;
        funcs_abi.insert(n_b_clone.clone(), Ok(f_b_clone));

        let uncached_abi = StageFnDigests::compute(&table_abi, &funcs_abi, None);
        let abi_groups = vec![PostAbiGroupDigestInput {
            plan: &abi_plan,
            dirty_fns: vec![n_b_clone.clone()],
            site_retargeted: BTreeSet::new(),
        }];
        let cold_abi = cold_post.clone().advance_to_post_abi_cached(
            &table_abi,
            &funcs_abi,
            &cache,
            &abi_groups,
            &BTreeSet::new(),
        );
        assert_digests_eq(&cold_abi, &uncached_abi, true);

        // Warm hit on `part_post_abi_digests`!
        let warm_abi = cold_post.clone().advance_to_post_abi_cached(
            &table_abi,
            &funcs_abi,
            &cache,
            &abi_groups,
            &BTreeSet::new(),
        );
        assert_digests_eq(&warm_abi, &uncached_abi, true);

        // Fail-closed `FlatSig` change: mutate `expected_flat` via a different `FlatSig` and confirm
        // cached Post-ABI still matches uncached!
        let mut planned_alt = PlannedAbi::default();
        let sig_b_alt = FlatSig::from_parts(vec![None], FlatReturnMode::Canonical);
        planned_alt.register_clone_bstr(f_b.item, &n_b, n_b_clone.clone(), clone_id, sig_b_alt);
        let mut pool_alt = NamePool::default();
        let abi_plan_alt = planned_alt.finalize_generated_names(&mut pool_alt);
        let abi_groups_alt = vec![PostAbiGroupDigestInput {
            plan: &abi_plan_alt,
            dirty_fns: vec![n_b_clone],
            site_retargeted: BTreeSet::new(),
        }];
        let warm_abi_alt = cold_post.clone().advance_to_post_abi_cached(
            &table_abi,
            &funcs_abi,
            &cache,
            &abi_groups_alt,
            &BTreeSet::new(),
        );
        assert_digests_eq(&warm_abi_alt, &uncached_abi, true);

        // --- 4. `apply_precomputed_and_update` refreshes `raw` from live `raw_ins` ---
        let snap_a = cold_post
            .snapshot_fn_digest(&n_a)
            .expect("snapshot must exist for part_a_fn");
        let mut precomputed = BTreeMap::new();
        precomputed.insert(n_a, snap_a);
        let mut updated = StageFnDigests::compute(&table_swapped, &funcs, None);
        updated.apply_precomputed_and_update(
            &precomputed,
            &BTreeSet::new(),
            &table_swapped,
            &funcs,
            false,
        );
        assert_digests_eq(&updated, &uncached_swapped, true);
    }

    #[test]
    fn deliverable2_local_raw_id_matches_hydrated_vs_thin_canonical_origins() {
        use mires_object::jir::origin::{Origin, OriginKind, SourceFact};
        use mires_object::jir::summary::{ItemSummary, SummaryPayload, ThinFlags, ThinSummary};

        let (mut interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let file_sid = interns.intern_str("src/lib.rs");
        let path_sid = interns.intern_str("demo::origin_fn");
        let local_sid = interns.intern_str("x");
        let sf1 = interns.intern_source_fact(SourceFact {
            file: file_sid,
            line: 42,
            col: 9,
        });
        let sf2 = interns.intern_source_fact(SourceFact {
            file: file_sid,
            line: 99,
            col: 3,
        });
        let interns = Arc::new(interns);

        let mut origins_a = OriginTable::empty(path_sid);
        origins_a.root = Some(sf1);
        origins_a.origins.push(Origin {
            kind: OriginKind::Statement,
            source: Some(sf1),
            local_name: Some(local_sid),
            inline_stack: Vec::new(),
        });

        let mut origins_b = origins_a.clone();
        origins_b.origins[OriginId(0)].source = Some(sf2);

        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 901,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item_id,
            Signature {
                arguments: vec![t_u32],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p0 = b.param(t_u32, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        let func = b.finish();

        let body = Body::Function(mires_object::jir::semantic::FnBody {
            item: item_id,
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::from(vec![
                mires_object::jir::semantic::BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: mires_object::jir::semantic::Terminator::Return,
                },
            ]),
        });
        let mut thin = ThinSummary::of_with_origins(&body, Some(&origins_a), &interns);
        thin.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
        assert!(thin.has_canonical_hashes());
        assert_eq!(
            thin.origin_full_hash,
            ThinSummary::compute_origin_full_hash(Some(&origins_a), &interns)
        );

        let name = JsName::new("origin_fn".to_owned());
        let mut summary_a = ItemSummary::synthetic_available(name.clone(), Some(item_id));
        if let SummaryPayload::Available {
            body_hash,
            semantic_hash,
            thin: thin_slot,
            ..
        } = &mut summary_a.payload
        {
            *body_hash = test_hash(b"b");
            *semantic_hash = test_hash(b"s");
            *thin_slot = Some(thin);
        }

        let mut item_warm = mk_item(name.as_str(), Arc::clone(&interns));
        item_warm.jir = crate::item::LinkJir::from_decoded(
            summary_a.clone(),
            body.clone(),
            origins_a.clone(),
            Arc::clone(&interns),
        );

        let mut item_cold = mk_item(name.as_str(), Arc::clone(&interns));
        item_cold.jir = crate::item::LinkJir::Decoded {
            summary: Arc::new(summary_a),
            object: None,
            linked_interns: Some(Arc::clone(&interns)),
            body: Box::new(body.clone()),
            origins: None,
        };
        assert!(item_warm.jir.origins().is_some());
        assert!(item_cold.jir.origins().is_none());

        let mut table_warm = BTreeMap::new();
        table_warm.insert(name.clone(), item_warm);
        let mut table_cold = BTreeMap::new();
        table_cold.insert(name.clone(), item_cold);
        let mut funcs = BTreeMap::new();
        funcs.insert(name.clone(), Ok(func));

        let d_warm = StageFnDigests::compute(&table_warm, &funcs, None);
        let d_cold = StageFnDigests::compute(&table_cold, &funcs, None);
        assert_eq!(
            d_warm.local_raw_of(&name),
            d_cold.local_raw_of(&name),
            "hydrated WARM origins and COLD thin.origin_full_hash must yield identical local_raw_id"
        );
        assert_eq!(d_warm.raw_of(&name), d_cold.raw_of(&name));
        assert_eq!(d_warm.exact_of(&name), d_cold.exact_of(&name));

        // Single-fn incremental path (`add_or_update_items`) must also match identically.
        let mut d_inc = d_cold.clone();
        let touched: BTreeSet<JsName> = [name.clone()].into_iter().collect();
        d_inc.add_or_update_items(&touched, &table_warm, &funcs, false);
        assert_eq!(d_inc.local_raw_of(&name), d_cold.local_raw_of(&name));

        // Changing a span/line in `OriginTable` MUST fail closed and change `local_raw_id`.
        let mut thin_b = ThinSummary::of_with_origins(&body, Some(&origins_b), &interns);
        thin_b.flags.insert(ThinFlags::MAY_READ_ORIGIN_SPANS);
        let mut summary_b = ItemSummary::synthetic_available(name.clone(), Some(item_id));
        if let SummaryPayload::Available {
            body_hash,
            semantic_hash,
            thin: thin_slot,
            ..
        } = &mut summary_b.payload
        {
            *body_hash = test_hash(b"b");
            *semantic_hash = test_hash(b"s");
            *thin_slot = Some(thin_b);
        }
        let mut item_mutated = mk_item(name.as_str(), Arc::clone(&interns));
        item_mutated.jir =
            crate::item::LinkJir::from_decoded(summary_b, body, origins_b, Arc::clone(&interns));
        let mut table_mut = BTreeMap::new();
        table_mut.insert(name.clone(), item_mutated);
        let d_mut = StageFnDigests::compute(&table_mut, &funcs, None);
        assert_ne!(
            d_warm.local_raw_of(&name),
            d_mut.local_raw_of(&name),
            "mutated origin span/line must fail closed and change local_raw_id"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies vite-react-app Vec<Todo> + BoxNew + GlobalAllocator/StoreThrough positive equivalence and all fail-closed boundaries"
    )]
    fn deliverable3_vite_react_vec_todo_box_new_and_store_through_equiv() {
        use mires_object::jir::semantic::StandardOperation;

        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_box_new = interns.intern_str("mires.host.boxnew");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_propset = interns.intern_str("mires.host.propset");
        let s_str_from = interns.intern_str("alloc::string::mires_str_from_str");
        let s_vec_from = interns.intern_str("alloc::vec::mires_vec_from_array");
        let s_alloc = interns.intern_str("__rust_alloc");
        let s_opaque = interns.intern_str("opaque_escape_fn");
        let s_copy = interns.intern_str("copy_nonoverlapping");
        let s_write = interns.intern_str("write_via_move");
        let s_k_title = interns.intern_str("title");
        let s_k_class = interns.intern_str("className");
        let s_r2 = interns.intern_str("Compile Rust to native ESM (r2)");
        let s_r3 = interns.intern_str("Compile Rust to native ESM (r3)");
        let s_utf8 = interns.intern_str("Compile Rust to native ESM (r3 🚀)");
        let s_empty = interns.intern_str("");
        let s_marker = interns.intern_str("__mires_internal_marker");
        let s_key_res = interns.intern_str("key");
        let ext_bytes = interns.intern_bytes(b"console.log");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("initial_todos_ssr", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 951,
            },
            instantiation: 0,
        };
        let mk_host = |sec: StrId, h: u64| {
            CallSemantic::Host(HostPayload::Marker {
                section: sec,
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: h,
                },
                helpers: Vec::new(),
            })
        };

        // 1. Positive: `vite-react-app` SSR `initial_todos()` -> `NativeStrFromStr` ->
        //    `Aggregate(Todo)` -> `Aggregate([Todo; 2])` -> `NativeVecFromArray` -> `HostBox::new`.
        let build_todos_box_new = |title_sid: StrId| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let lit = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(title_sid)),
                t_ref_str,
                OriginId(0),
            );
            let title_str = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_str_from,
                    },
                    args: vec![lit],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrFromStr),
                },
                t_ref_str,
                OriginId(0),
            );
            let id_c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let todo = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_ref_str,
                    variant: 0,
                    active_field: None,
                    fields: vec![id_c, title_str],
                },
                t_ref_str,
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_ref_str,
                    variant: 0,
                    active_field: None,
                    fields: vec![todo],
                },
                t_ref_str,
                OriginId(0),
            );
            let vec_val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_vec_from,
                    },
                    args: vec![arr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
                },
                t_ref_str,
                OriginId(0),
            );
            let boxed = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_box_new,
                    },
                    args: vec![vec_val],
                    track_caller: CallerLocation::None,
                    semantic: mk_host(s_box_new, 952),
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(boxed)));
            b.finish()
        };
        let f_r2 = build_todos_box_new(s_r2);
        let f_r3 = build_todos_box_new(s_r3);
        assert_eq!(
            compute_non_react_equiv_hash(&item.name, &item, &f_r2, &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &f_r3, &interns, tt),
            "Vec<Todo> -> HostBox::new display text edit must match non_react_equiv"
        );
        assert_eq!(
            compute_react_equiv_hash(&item.name, &item, &f_r2, &interns, tt),
            compute_react_equiv_hash(&item.name, &item, &f_r3, &interns, tt),
            "Vec<Todo> -> HostBox::new display text edit must match react_equiv"
        );

        // Fail-closed checks on marker, reserved key, empty, and non-ASCII strings.
        for (label, bad_sid) in [
            ("marker", s_marker),
            ("empty", s_empty),
            ("non-ASCII", s_utf8),
        ] {
            let f_bad = build_todos_box_new(bad_sid);
            assert_ne!(
                compute_non_react_equiv_hash(&item.name, &item, &f_r2, &interns, tt),
                compute_non_react_equiv_hash(&item.name, &item, &f_bad, &interns, tt),
                "{label} string must fail closed in non_react_equiv"
            );
            assert_ne!(
                compute_react_equiv_hash(&item.name, &item, &f_r2, &interns, tt),
                compute_react_equiv_hash(&item.name, &item, &f_bad, &interns, tt),
                "{label} string must fail closed in react_equiv"
            );
        }
        assert_ne!(
            compute_react_equiv_hash(&item.name, &item, &f_r2, &interns, tt),
            compute_react_equiv_hash(
                &item.name,
                &item,
                &build_todos_box_new(s_key_res),
                &interns,
                tt,
            ),
            "React reserved key string must fail closed in react_equiv"
        );

        // 2. Fresh `GlobalAllocator` + `StoreThrough` / `CopyNonOverlapping` / `WriteViaMove`
        //    alongside an UNRELATED `Deref` -> `HostPayload::Extern` sink:
        //    - When fresh alloc does NOT escape (`escape = false`), matches BOTH equiv hashes.
        //    - When fresh alloc escapes (`escape = true`), MUST fail closed in BOTH!
        let build_fresh_alloc_store = |title_sid: StrId, escape_alloc: bool| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let ext_ptr = b.param(t_ref_str, OriginId(0));
            let size = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let alloc_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_alloc,
                    },
                    args: vec![size],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::GlobalAllocator,
                },
                t_ref_str,
                OriginId(0),
            );
            let lit = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(title_sid)),
                t_ref_str,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough {
                    ptr: alloc_ptr,
                    v: lit,
                },
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_copy,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![lit, alloc_ptr, size],
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_write,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![alloc_ptr, lit],
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            if escape_alloc {
                let _escaped = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id,
                            link_name: s_opaque,
                        },
                        args: vec![alloc_ptr],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    t_ref_str,
                    OriginId(0),
                );
            }
            let derefed = b.op(
                FuncBuilder::ENTRY,
                OpKind::Deref(ext_ptr),
                t_ref_str,
                OriginId(0),
            );
            let _ext = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_opaque,
                    },
                    args: vec![derefed],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                },
                t_ref_str,
                OriginId(0),
            );
            let _boxed = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_box_new,
                    },
                    args: vec![alloc_ptr],
                    track_caller: CallerLocation::None,
                    semantic: mk_host(s_box_new, 953),
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ext_ptr)));
            b.finish()
        };
        assert_eq!(
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_fresh_alloc_store(s_r2, false),
                &interns,
                tt,
            ),
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_fresh_alloc_store(s_r3, false),
                &interns,
                tt,
            ),
            "unescaped GlobalAllocator + StoreThrough/CopyNonOverlapping/WriteViaMove must match non_react_equiv"
        );
        assert_eq!(
            compute_react_equiv_hash(
                &item.name,
                &item,
                &build_fresh_alloc_store(s_r2, false),
                &interns,
                tt,
            ),
            compute_react_equiv_hash(
                &item.name,
                &item,
                &build_fresh_alloc_store(s_r3, false),
                &interns,
                tt,
            ),
            "unescaped GlobalAllocator + StoreThrough/CopyNonOverlapping/WriteViaMove must match react_equiv"
        );
        assert_ne!(
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_fresh_alloc_store(s_r2, true),
                &interns,
                tt,
            ),
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_fresh_alloc_store(s_r3, true),
                &interns,
                tt,
            ),
            "escaped GlobalAllocator with sensitive Deref must fail closed in non_react_equiv"
        );
        assert_ne!(
            compute_react_equiv_hash(
                &item.name,
                &item,
                &build_fresh_alloc_store(s_r2, true),
                &interns,
                tt,
            ),
            compute_react_equiv_hash(
                &item.name,
                &item,
                &build_fresh_alloc_store(s_r3, true),
                &interns,
                tt,
            ),
            "escaped GlobalAllocator with sensitive Deref must fail closed in react_equiv"
        );

        // 3. `ObjLit` even key vs odd value, `PropGet` key, `PropSet` key vs value in `non_react_equiv`.
        let build_host_prop = |sec: StrId, k_sid: StrId, v_sid: StrId, with_target: bool| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let obj = b.param(t_ref_str, OriginId(0));
            let k = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(k_sid)),
                t_ref_str,
                OriginId(0),
            );
            let v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(v_sid)),
                t_ref_str,
                OriginId(0),
            );
            let args = if with_target {
                if sec == s_propget {
                    vec![obj, k]
                } else {
                    vec![obj, k, v]
                }
            } else {
                vec![k, v]
            };
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: sec,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: mk_host(sec, 954),
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };
        // ObjLit odd value matches; even key fails closed.
        assert_eq!(
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_objlit, s_k_title, s_r2, false),
                &interns,
                tt,
            ),
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_objlit, s_k_title, s_r3, false),
                &interns,
                tt,
            ),
        );
        assert_ne!(
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_objlit, s_k_title, s_r2, false),
                &interns,
                tt,
            ),
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_objlit, s_k_class, s_r2, false),
                &interns,
                tt,
            ),
        );
        // PropGet key fails closed.
        assert_ne!(
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_propget, s_k_title, s_r2, true),
                &interns,
                tt,
            ),
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_propget, s_k_class, s_r2, true),
                &interns,
                tt,
            ),
        );
        // PropSet key fails closed; PropSet value matches.
        assert_ne!(
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_propset, s_k_title, s_r2, true),
                &interns,
                tt,
            ),
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_propset, s_k_class, s_r2, true),
                &interns,
                tt,
            ),
        );
        assert_eq!(
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_propset, s_k_title, s_r2, true),
                &interns,
                tt,
            ),
            compute_non_react_equiv_hash(
                &item.name,
                &item,
                &build_host_prop(s_propset, s_k_title, s_r3, true),
                &interns,
                tt,
            ),
        );
    }

    #[test]
    fn deliverable4_fe_opt_snapshot_and_install_fat_region_cache_invariants() {
        let cache = PostOB1MemCache::new();
        let n_unchanged = JsName::new("fe_unchanged".to_owned());
        let n_edited = JsName::new("fe_edited".to_owned());
        let h_u = test_hash(b"lr_u_v1");
        let h_e1 = test_hash(b"lr_e_v1");
        let h_e2 = test_hash(b"lr_e_v2");

        // 1. Diff-based `field_effects_opt_snapshot`: identifies unchanged vs edited fns.
        let mut snap_lr = BTreeMap::new();
        snap_lr.insert(n_unchanged.clone(), h_u);
        snap_lr.insert(n_edited.clone(), h_e1);
        let env_fe = test_hash(b"fe_opt_env_v1");
        cache.insert_fe_opt_snapshot(
            env_fe,
            Arc::new(CachedFieldEffectsOptSnapshot {
                fn_local_raw_hashes: Arc::new(snap_lr),
                modified_funcs: BTreeMap::new(),
                modified_fn_digests: BTreeMap::new(),
                unchanged_nonzero_stats: vec![(n_unchanged.clone(), OptStats::default())],
            }),
        );
        let hit_fe = cache
            .get_fe_opt_snapshot(env_fe)
            .expect("fe_opt_snapshot must hit for matching env_digest");
        assert_eq!(hit_fe.fn_local_raw_hashes.get(&n_unchanged), Some(&h_u));
        assert_ne!(hit_fe.fn_local_raw_hashes.get(&n_edited), Some(&h_e2));
        assert!(cache
            .get_fe_opt_snapshot(test_hash(b"fe_opt_env_v2"))
            .is_none());

        // 2. `probe_install_fat_region` fail-closed invariants.
        let n_fat = JsName::new("fat_only_fn".to_owned());
        let n_clone_src = JsName::new("shared_clone_src".to_owned());
        let env_fat = test_hash(b"install_fat_env_v1");
        let exact_v1 = Arc::new(BTreeMap::from([
            (n_fat.clone(), test_hash(b"ex_fat_v1")),
            (n_clone_src.clone(), test_hash(b"ex_src_v1")),
        ]));
        let equiv_v1 = Arc::new(BTreeMap::from([
            (n_fat.clone(), test_hash(b"eq_fat")),
            (n_clone_src.clone(), test_hash(b"eq_src")),
        ]));
        let lr_fat_v1 = test_hash(b"lr_fat_v1");
        let lr_fat_v2 = test_hash(b"lr_fat_v2");
        let lr_src_v1 = test_hash(b"lr_src_v1");
        let lr_src_v2 = test_hash(b"lr_src_v2");

        let mk_entry = |can_replay: bool| {
            Arc::new(CachedInstallFatRegion {
                str_region: CachedInstalledStrRegion::UniformFat,
                fat_str_opt: FatStrOptCtx::default(),
                disabled_native_string: false,
                added_table_items: BTreeMap::new(),
                updated_vtable_items: BTreeMap::new(),
                added_funcs: BTreeMap::new(),
                added_repr_bodies: BTreeMap::new(),
                added_item_index: Vec::new(),
                modified_existing_funcs: BTreeMap::new(),
                cloned_source_local_raw_hashes: BTreeMap::from([(n_clone_src.clone(), lr_src_v1)]),
                pre_install_fn_local_raw: BTreeMap::from([(n_fat.clone(), lr_fat_v1)]),
                region_id_retargets: BTreeMap::new(),
                region_name_retargets: BTreeMap::new(),
                std_id_retargets: BTreeMap::new(),
                std_name_retargets: BTreeMap::new(),
                map_bridged_nstr_semantics: false,
                can_replay_edited_fat_only: can_replay,
                added_fn_digests: BTreeMap::new(),
                modified_fn_digests: BTreeMap::new(),
            })
        };

        cache.insert_install_fat_region(
            env_fat,
            Arc::clone(&exact_v1),
            Arc::clone(&equiv_v1),
            mk_entry(true),
        );

        // Equivalent edit to `fat_only_fn` with unchanged `shared_clone_src`: HIT when `can_replay == true`.
        let exact_fat_edited = BTreeMap::from([
            (n_fat.clone(), test_hash(b"ex_fat_v2")),
            (n_clone_src.clone(), test_hash(b"ex_src_v1")),
        ]);
        let hit_replay = cache.probe_install_fat_region(
            env_fat,
            &exact_fat_edited,
            |n| {
                if n == &n_fat {
                    Some(lr_fat_v2)
                } else {
                    Some(lr_src_v1)
                }
            },
            |n| equiv_v1.get(n).copied(),
        );
        assert!(
            hit_replay.is_some(),
            "equiv-matching edit to fat_only fn must hit when can_replay_edited_fat_only == true"
        );

        // Changing a `cloned_source_local_raw_hashes` entry MUST fail closed.
        let miss_src = cache.probe_install_fat_region(
            env_fat,
            &exact_fat_edited,
            |n| {
                if n == &n_fat {
                    Some(lr_fat_v2)
                } else {
                    Some(lr_src_v2)
                }
            },
            |n| equiv_v1.get(n).copied(),
        );
        assert!(
            miss_src.is_none(),
            "edited cloned source must fail closed in probe_install_fat_region"
        );

        // When `can_replay_edited_fat_only == false`, editing ANY candidate in
        // `pre_install_fn_local_raw` (even one absent from `modified_existing_funcs`) MUST fail closed.
        let env_no_replay = test_hash(b"install_fat_env_no_replay");
        cache.insert_install_fat_region(
            env_no_replay,
            Arc::clone(&exact_v1),
            Arc::clone(&equiv_v1),
            mk_entry(false),
        );
        let miss_no_replay = cache.probe_install_fat_region(
            env_no_replay,
            &exact_fat_edited,
            |n| {
                if n == &n_fat {
                    Some(lr_fat_v2)
                } else {
                    Some(lr_src_v1)
                }
            },
            |n| equiv_v1.get(n).copied(),
        );
        assert!(
            miss_no_replay.is_none(),
            "edited candidate fn must fail closed when can_replay_edited_fat_only == false"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies bit-identical StageFnDigests across RUN 1 Decoded vs RUN 2 EvictedFn/Encoded for Fn, Vtable, and Static items plus fail-closed mutations"
    )]
    fn decode_invariant_non_fn_digests_match_across_decoded_evicted_and_encoded() {
        use mires_object::index_vec::IndexVec;
        use mires_object::item::FnBodyHeader;
        use mires_object::jir::codec::Codec;
        use mires_object::jir::hash::HashAlgorithm;
        use mires_object::jir::semantic::{
            BasicBlock, DirectItemRef, FnBody, Local, LocalRole, StaticBody, Terminator, VtableBody,
        };
        use mires_object::jir::JIR_SCHEMA;
        use mires_object::object::{Header, ItemInput, ItemInputBody, ItemMeta, Writer};

        let (mut interns, t_u32, t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_meth = interns.intern_str("trait_method_impl");
        let s_meth_remapped = interns.intern_str("trait_method_impl$fstr");
        let s_drop = interns.intern_str("drop_u32");
        let s_origin_path = interns.intern_str("crate::demo");

        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mk_fn_body = |id: ItemId, semantic: BodySemantic| {
            let mut locals = IndexVec::new();
            locals.push(Local {
                role: LocalRole::Return,
                ty: t_u32,
            });
            let mut blocks = IndexVec::new();
            blocks.push(BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            });
            Body::Function(FnBody {
                item: id,
                semantic,
                signature: Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
                locals,
                blocks,
            })
        };

        let active_name = JsName::new("active_fn".to_owned());
        let non_fn_evicted_name = JsName::new("sibling_evicted_fn".to_owned());
        let non_fn_encoded_name = JsName::new("sibling_encoded_drop_glue".to_owned());
        let vtable_name = JsName::new("my_vtable".to_owned());
        let static_name = JsName::new("my_static".to_owned());

        let active_body = mk_fn_body(mk_id(10), BodySemantic::Ordinary);
        let evicted_fn_body = mk_fn_body(mk_id(11), BodySemantic::Ordinary);
        let drop_glue_body = mk_fn_body(
            mk_id(12),
            BodySemantic::DropGlue {
                ty: t_u32,
                loop_bound: DropGlueLoop::General,
            },
        );
        let vtable_body = Body::Vtable(VtableBody {
            item: mk_id(13),
            concrete: t_u32,
            trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                DefinitionId {
                    crate_id: 7,
                    local_hash: 99,
                },
            )),
            drop_in_place: Some(DirectItemRef {
                item: mk_id(12),
                link_name: s_drop,
            }),
            size: 4,
            align: std::num::NonZeroU64::new(4).expect("non-zero"),
            methods: vec![
                VtableMethod::Method(DirectItemRef {
                    item: mk_id(11),
                    link_name: s_meth,
                }),
                VtableMethod::Vacant,
            ],
        });
        let static_body = Body::Static(StaticBody {
            item: mk_id(14),
            ty: t_u32,
            mutable: false,
            init: ConstTree::Scalar {
                bits: 77,
                width: IntWidth::W32,
            },
        });

        let mut writer = Writer::new(
            Header {
                jir_schema: JIR_SCHEMA,
                rustc_version_hash: 1,
                data_layout: String::new(),
                crate_name: "demo_crate".to_owned(),
                codec: Codec::None,
                hash: HashAlgorithm::SipHash13x128,
            },
            interns.clone(),
        );
        let mk_meta = |name: &JsName| ItemMeta {
            debug_path: format!("demo::{}", name.as_str()),
            dts: None,
            allocator_provider: AllocatorProvider::Default,
            zombies: Vec::new(),
        };
        let empty_origins = OriginTable::empty(s_origin_path);
        let mut push_one = |name: &JsName, kind: ItemKind, body: &Body, deps: Vec<JsName>| {
            writer.push_item(ItemInput {
                key: SemanticKey {
                    link_name: name.clone(),
                    item: Some(body.item()),
                },
                body: ItemInputBody::Available {
                    body,
                    origins: &empty_origins,
                },
                deps,
                kind,
                linkage: Linkage::internal(),
                meta: mk_meta(name),
            });
        };
        push_one(&active_name, ItemKind::Fn, &active_body, Vec::new());
        push_one(
            &non_fn_evicted_name,
            ItemKind::Fn,
            &evicted_fn_body,
            Vec::new(),
        );
        push_one(
            &non_fn_encoded_name,
            ItemKind::Fn,
            &drop_glue_body,
            Vec::new(),
        );
        push_one(
            &vtable_name,
            ItemKind::Vtable,
            &vtable_body,
            vec![non_fn_evicted_name.clone(), non_fn_encoded_name.clone()],
        );
        push_one(&static_name, ItemKind::Static, &static_body, Vec::new());
        let obj_bytes = writer.finish(&BTreeMap::new());
        let raw_obj = mires_object::object::read(&obj_bytes)
            .expect("open object")
            .expect("valid object magic");
        let (object, tables) = raw_obj.into_parts();
        let obj = Arc::new(object);
        let shared_interns = Arc::new(interns);

        let find_summary = |name: &JsName| {
            Arc::new(
                tables
                    .records
                    .iter()
                    .find(|r| &r.summary.key.link_name == name)
                    .expect("summary exists")
                    .summary
                    .clone(),
            )
        };
        let mk_link_item = |name: &JsName, kind: ItemKind, jir: LinkJir| LinkItem {
            name: name.clone(),
            kind,
            js: String::new(),
            linkage: Linkage::internal(),
            refs: BTreeSet::new(),
            debug_path: format!("demo::{}", name.as_str()),
            crate_name: "demo_crate".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            synthesized: None,
            allocator_provider: AllocatorProvider::Default,
            zombies: Vec::new(),
            jir,
        };
        let mk_header = |body: &Body| {
            let Body::Function(fb) = body else {
                unreachable!()
            };
            Box::new(FnBodyHeader {
                item: fb.item,
                semantic: fb.semantic,
                signature: fb.signature.clone(),
                caller_location_tys: Vec::new(),
                has_host_block_or_extern: false,
                boundary_call_tys: Vec::new(),
                boundary_host_helpers: Vec::new(),
                std_call_crates: Vec::new(),
            })
        };

        // RUN 1 (COLD): every item is `LinkJir::Decoded`.
        let table_cold = BTreeMap::from([
            (
                active_name.clone(),
                mk_link_item(
                    &active_name,
                    ItemKind::Fn,
                    LinkJir::Decoded {
                        summary: find_summary(&active_name),
                        object: Some(Arc::clone(&obj)),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                        body: Box::new(active_body.clone()),
                        origins: None,
                    },
                ),
            ),
            (
                non_fn_evicted_name.clone(),
                mk_link_item(
                    &non_fn_evicted_name,
                    ItemKind::Fn,
                    LinkJir::Decoded {
                        summary: find_summary(&non_fn_evicted_name),
                        object: Some(Arc::clone(&obj)),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                        body: Box::new(evicted_fn_body.clone()),
                        origins: None,
                    },
                ),
            ),
            (
                non_fn_encoded_name.clone(),
                mk_link_item(
                    &non_fn_encoded_name,
                    ItemKind::Fn,
                    LinkJir::Decoded {
                        summary: find_summary(&non_fn_encoded_name),
                        object: Some(Arc::clone(&obj)),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                        body: Box::new(drop_glue_body),
                        origins: None,
                    },
                ),
            ),
            (
                vtable_name.clone(),
                mk_link_item(
                    &vtable_name,
                    ItemKind::Vtable,
                    LinkJir::Decoded {
                        summary: find_summary(&vtable_name),
                        object: Some(Arc::clone(&obj)),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                        body: Box::new(vtable_body.clone()),
                        origins: None,
                    },
                ),
            ),
            (
                static_name.clone(),
                mk_link_item(
                    &static_name,
                    ItemKind::Static,
                    LinkJir::Decoded {
                        summary: find_summary(&static_name),
                        object: Some(Arc::clone(&obj)),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                        body: Box::new(static_body),
                        origins: None,
                    },
                ),
            ),
        ]);

        // RUN 2 (WARM): active_fn & sibling_evicted_fn are `EvictedFn`; drop_glue, vtable, and
        // static remain `Encoded`!
        let table_warm = BTreeMap::from([
            (
                active_name.clone(),
                mk_link_item(
                    &active_name,
                    ItemKind::Fn,
                    LinkJir::EvictedFn {
                        summary: find_summary(&active_name),
                        object: Arc::clone(&obj),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                        header: mk_header(&active_body),
                        origins: None,
                    },
                ),
            ),
            (
                non_fn_evicted_name.clone(),
                mk_link_item(
                    &non_fn_evicted_name,
                    ItemKind::Fn,
                    LinkJir::EvictedFn {
                        summary: find_summary(&non_fn_evicted_name),
                        object: Arc::clone(&obj),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                        header: mk_header(&evicted_fn_body),
                        origins: None,
                    },
                ),
            ),
            (
                non_fn_encoded_name.clone(),
                mk_link_item(
                    &non_fn_encoded_name,
                    ItemKind::Fn,
                    LinkJir::Encoded {
                        summary: find_summary(&non_fn_encoded_name),
                        object: Arc::clone(&obj),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                    },
                ),
            ),
            (
                vtable_name.clone(),
                mk_link_item(
                    &vtable_name,
                    ItemKind::Vtable,
                    LinkJir::Encoded {
                        summary: find_summary(&vtable_name),
                        object: Arc::clone(&obj),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                    },
                ),
            ),
            (
                static_name.clone(),
                mk_link_item(
                    &static_name,
                    ItemKind::Static,
                    LinkJir::Encoded {
                        summary: find_summary(&static_name),
                        object: Arc::clone(&obj),
                        linked_interns: Some(Arc::clone(&shared_interns)),
                    },
                ),
            ),
        ]);

        let active_ssa = {
            let mut b = FuncBuilder::new(
                mk_id(10),
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 5,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            b.finish()
        };
        let funcs: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(active_name.clone(), Ok(active_ssa))]);
        let live: BTreeSet<JsName> = table_cold.keys().cloned().collect();

        let d_cold = StageFnDigests::compute(&table_cold, &funcs, None);
        let d_warm = StageFnDigests::compute(&table_warm, &funcs, None);

        assert_eq!(
            d_cold.non_fn_digest, d_warm.non_fn_digest,
            "RUN 1 Decoded and RUN 2 EvictedFn/Encoded must produce bit-identical non_fn_digest"
        );
        assert_eq!(
            d_cold.all_universes_digest(),
            d_warm.all_universes_digest(),
            "RUN 1 Decoded and RUN 2 EvictedFn/Encoded must produce bit-identical all_universes_digest"
        );
        assert_eq!(
            d_cold.universes_digest(&live),
            d_warm.universes_digest(&live),
            "RUN 1 Decoded and RUN 2 EvictedFn/Encoded must produce bit-identical universes_digest"
        );
        assert_eq!(d_cold.exact, d_warm.exact, "exact must be bit-identical");
        assert_eq!(d_cold.raw_id, d_warm.raw_id, "raw_id must be bit-identical");
        assert_eq!(
            d_cold.local_raw_id, d_warm.local_raw_id,
            "local_raw_id must be bit-identical"
        );

        // Also check cached Pre-O and Post-O match uncached bit-for-bit across Cold -> Warm!
        let cache = PostOB1MemCache::new();
        let pre_cold =
            StageFnDigests::compute_pre_o_cached(&table_cold, &funcs, &cache, &[], |_, _| None);
        let pre_warm =
            StageFnDigests::compute_pre_o_cached(&table_warm, &funcs, &cache, &[], |_, _| None);
        assert_eq!(pre_cold.non_fn_digest, d_cold.non_fn_digest);
        assert_eq!(pre_warm.non_fn_digest, d_cold.non_fn_digest);
        assert_eq!(
            pre_warm.all_universes_digest(),
            d_cold.all_universes_digest()
        );

        // Fail-closed: mutating a decoded `Body::Vtable` in-place (like `fat_region::remap_vtable_item`)
        // MUST invalidate `non_fn_digest` even though `summary` still carries the old `semantic_hash`.
        let mut table_mut_vt = table_cold;
        if let Some(vt_item) = table_mut_vt.get_mut(&vtable_name) {
            if let Some(vt) = vt_item.jir.body_mut().and_then(Body::as_vtable_mut) {
                vt.methods[0] = VtableMethod::Method(DirectItemRef {
                    item: mk_id(11),
                    link_name: s_meth_remapped,
                });
            }
        }
        let d_mut_vt = StageFnDigests::compute(&table_mut_vt, &funcs, None);
        assert_ne!(
            d_mut_vt.non_fn_digest, d_cold.non_fn_digest,
            "in-place mutated Body::Vtable must fail closed and change non_fn_digest"
        );

        // Unused helper locals suppressed cleanly.
        let _ = (t_f64, t_ref_str);
    }

    #[test]
    fn dso_equiv_matches_display_strings_in_static_fn_and_fails_closed_on_scalars_and_keys() {
        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_stat = interns.intern_str("GLOBAL_FLAG");
        let s_reader = interns.intern_str("read_flag_with_arg");
        let s_txt1 = interns.intern_str("Compile Rust to native ESM");
        let s_txt2 = interns.intern_str("Compile Rust to native ESM (v2)");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_k1 = interns.intern_str("title");
        let s_k2 = interns.intern_str("label");
        let interns = Arc::new(interns);
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 991,
            },
            instantiation: 0,
        };
        let reader_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 992,
            },
            instantiation: 0,
        };
        let fname = JsName::new("static_user_fn".to_owned());
        let rname = JsName::new("read_flag_with_arg".to_owned());
        let item = mk_item(fname.as_str(), Arc::clone(&interns));
        let ritem = mk_item(rname.as_str(), Arc::clone(&interns));
        let table = BTreeMap::from([(fname.clone(), item), (rname, ritem)]);

        let build_fn = |txt_sid: StrId, key_sid: StrId, static_arg: u128, unrelated_sc: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let st = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(mires_object::jir::semantic::StaticRef {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 77,
                        },
                        link_name: s_stat,
                    }),
                    offset: 0,
                }),
                t_u32,
                OriginId(0),
            );
            let sc_arg = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: static_arg,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let _call_res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: reader_id,
                        link_name: s_reader,
                    },
                    args: vec![st, sc_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                OriginId(0),
            );
            let _unrelated = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: unrelated_sc,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let k = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(key_sid)),
                t_ref_str,
                OriginId(0),
            );
            let v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(txt_sid)),
                t_ref_str,
                OriginId(0),
            );
            let obj = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_objlit,
                    },
                    args: vec![k, v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_objlit,
                        def: DefinitionId {
                            crate_id: 1,
                            local_hash: 2,
                        },
                        helpers: Vec::new(),
                    }),
                },
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(obj)));
            b.finish()
        };

        let f_base = build_fn(s_txt1, s_k1, 42, 17);
        let f_str_edit = build_fn(s_txt2, s_k1, 42, 17);
        let f_unrelated_sc_edit = build_fn(s_txt1, s_k1, 42, 19);
        let f_static_arg_edit = build_fn(s_txt1, s_k1, 99, 17);
        let f_key_edit = build_fn(s_txt1, s_k2, 42, 17);

        let funcs_base: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(fname.clone(), Ok(f_base))]);
        let funcs_str: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(fname.clone(), Ok(f_str_edit))]);
        let funcs_unrelated: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(fname.clone(), Ok(f_unrelated_sc_edit))]);
        let funcs_sc: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(fname.clone(), Ok(f_static_arg_edit))]);
        let funcs_key: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(fname.clone(), Ok(f_key_edit))]);

        let mut d_base = StageFnDigests::compute(&table, &funcs_base, None);
        let d_str = StageFnDigests::compute(&table, &funcs_str, None);
        let d_unrelated = StageFnDigests::compute(&table, &funcs_unrelated, None);
        let d_sc = StageFnDigests::compute(&table, &funcs_sc, None);
        let d_key = StageFnDigests::compute(&table, &funcs_key, None);

        let all_dso_base = d_base.get_or_compute_all_equiv_dso_cached(&table, &funcs_base, None);
        assert_eq!(
            d_str.equiv_for_fn_dso(&fname, &table, &funcs_str),
            Some(all_dso_base[&fname]),
            "display-string edit in static-referencing fn must match DSO equiv"
        );
        assert_eq!(
            d_unrelated.equiv_for_fn_dso(&fname, &table, &funcs_unrelated),
            Some(all_dso_base[&fname]),
            "unrelated scalar edit in static-referencing fn must match DSO equiv"
        );
        assert_ne!(
            d_sc.equiv_for_fn_dso(&fname, &table, &funcs_sc),
            Some(all_dso_base[&fname]),
            "scalar passed to call alongside static ptr MUST fail closed in DSO equiv"
        );
        assert_ne!(
            d_key.equiv_for_fn_dso(&fname, &table, &funcs_key),
            Some(all_dso_base[&fname]),
            "ObjLit key edit in static-referencing fn MUST fail closed in DSO equiv"
        );
    }

    #[test]
    fn union_universes_digest_preserves_subset_invariance_across_mixed_headers_and_conflicts_and_fails_closed(
    ) {
        let mk_u = |hdr_tag: &[u8], entries: &[(u128, &[u8])]| {
            let header_hash = Hash128::of(hdr_tag);
            let mut pairs: Vec<(TypeId, Hash128)> = entries
                .iter()
                .map(|&(id, d)| (TypeId(id), Hash128::of(d)))
                .collect();
            pairs.sort_unstable();
            let full_canon =
                hash_type_table_entries(header_hash, pairs.len(), pairs.iter().copied());
            UniverseTypeTable {
                header_hash,
                entries: Arc::from(pairs),
                full_canon,
            }
        };

        // `u_raw`: unspecialized `obj.interns()` (`sentinel_none = None`)
        let u_raw = mk_u(b"hdr_raw", &[(1, b"u32"), (2, b"enum_raw")]);
        // `u_spec_a`: enum_repr-specialized `Arc<Interns>` (`sentinel_none = Some`)
        let u_spec_a = mk_u(
            b"hdr_spec",
            &[(1, b"u32"), (2, b"enum_spec_a"), (3, b"f64")],
        );
        // `u_spec_b`: second CGU in same header namespace disagreeing on TypeId(2)
        let u_spec_b = mk_u(
            b"hdr_spec",
            &[(1, b"u32"), (2, b"enum_spec_b"), (4, b"bool")],
        );
        // `u_subset_partial`: smaller merged `Arc<Interns>` created by `phase_o_partial_hit` on Run 2
        let u_subset_partial = mk_u(b"hdr_spec", &[(1, b"u32"), (2, b"enum_spec_a")]);

        // 1. Mixed headers (`u_raw` + `u_spec_a`) MUST remain invariant when adding a subset
        //    universe in `hdr_spec` (exact Run 1 Cold -> Run 2 Warm `phase_o_partial_hit` bug!).
        let base_mixed = compute_union_universes_digest(&[&u_raw, &u_spec_a]);
        let with_subset = compute_union_universes_digest(&[&u_raw, &u_spec_a, &u_subset_partial]);
        let reordered = compute_union_universes_digest(&[&u_subset_partial, &u_spec_a, &u_raw]);
        assert_eq!(
            base_mixed, with_subset,
            "adding subset universe under mixed headers must preserve union digest"
        );
        assert_eq!(
            base_mixed, reordered,
            "union digest must be order-independent"
        );

        // 2. Mixed headers + per-TypeId conflict (`u_spec_a` vs `u_spec_b`) MUST ALSO remain
        //    invariant when adding a subset universe of `u_spec_a`!
        let base_conflict = compute_union_universes_digest(&[&u_raw, &u_spec_a, &u_spec_b]);
        let conflict_with_subset =
            compute_union_universes_digest(&[&u_raw, &u_spec_a, &u_spec_b, &u_subset_partial]);
        assert_eq!(
            base_conflict, conflict_with_subset,
            "adding subset universe under mixed headers + per-TypeId conflict must preserve union digest"
        );

        // 3. Fail-closed checks: any mutated descriptor, new TypeId, new header, or dropped
        //    conflicting descriptor MUST change the union digest.
        let u_mutated = mk_u(b"hdr_spec", &[(3, b"f64_mutated")]);
        let u_new_ty = mk_u(b"hdr_spec", &[(99, b"brand_new_ty")]);
        let u_new_hdr = mk_u(b"hdr_other", &[(1, b"u32")]);
        assert_ne!(
            base_mixed,
            compute_union_universes_digest(&[&u_raw, &u_spec_a, &u_mutated]),
            "mutated TypeId descriptor must fail closed"
        );
        assert_ne!(
            base_mixed,
            compute_union_universes_digest(&[&u_raw, &u_spec_a, &u_new_ty]),
            "added TypeId must fail closed"
        );
        assert_ne!(
            base_mixed,
            compute_union_universes_digest(&[&u_raw, &u_spec_a, &u_new_hdr]),
            "added header namespace must fail closed"
        );
        assert_ne!(
            base_conflict, base_mixed,
            "dropping a conflicting TypeId descriptor must fail closed"
        );
    }

    #[test]
    fn pre_o_non_fn_handoff_reuses_non_fn_state_bit_identically_and_fails_closed_on_mutation_or_set_change(
    ) {
        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s1 = interns.intern_str("hello");
        let s2 = interns.intern_str("world");
        let arc_a = Arc::new(interns.clone());
        let mut interns_post = interns;
        let s3 = interns_post.intern_str("inlined_in_phase_o");
        let arc_b = Arc::new(interns_post);

        let mk_fn = |id_hash: u64, sid: StrId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: id_hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };

        let n_ok1 = JsName::new("ok_fn_1".to_owned());
        let n_ok2 = JsName::new("ok_fn_2".to_owned());
        let n_decl = JsName::new("declined_fn".to_owned());
        let n_static = JsName::new("my_static".to_owned());
        let n_synth = JsName::new("synth_no_interns".to_owned());

        let mut static_item = mk_item(n_static.as_str(), Arc::clone(&arc_a));
        static_item.kind = ItemKind::Static;
        let mut synth_item = mk_item(n_synth.as_str(), Arc::clone(&arc_a));
        synth_item.jir = LinkJir::Synthesized;

        let table_pre = BTreeMap::from([
            (n_ok1.clone(), mk_item(n_ok1.as_str(), Arc::clone(&arc_a))),
            (n_ok2.clone(), mk_item(n_ok2.as_str(), Arc::clone(&arc_a))),
            (n_decl.clone(), mk_item(n_decl.as_str(), Arc::clone(&arc_a))),
            (n_static.clone(), static_item),
            (n_synth, synth_item),
        ]);
        let decline = Decline::catalog()[0].clone();
        let funcs_pre: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (n_ok1.clone(), Ok(mk_fn(1, s1))),
            (n_ok2.clone(), Ok(mk_fn(2, s2))),
            (n_decl.clone(), Err(decline.clone())),
        ]);
        let live: BTreeSet<JsName> = table_pre.keys().cloned().collect();
        let cache = PostOB1MemCache::new();

        // 1. Pre-O cached matches uncached, and hands off non-Fn state.
        let uncached_pre = StageFnDigests::compute_without_raw(&table_pre, &funcs_pre, None);
        let pre =
            StageFnDigests::compute_pre_o_cached(&table_pre, &funcs_pre, &cache, &[], |_, _| None);
        assert_eq!(pre.non_fn_digest, uncached_pre.non_fn_digest);
        assert!(pre.is_declined(&n_decl));
        assert!(!pre.is_declined(&n_ok1));

        let mut handoff = pre.into_pre_o_non_fn_handoff(table_pre.len());

        // 2. Normal Phase O mutates only `n_ok2`'s `Arc<Interns>` and body -> handoff stays valid!
        let mut table_post = table_pre;
        table_post.insert(n_ok2.clone(), mk_item(n_ok2.as_str(), Arc::clone(&arc_b)));
        handoff.note_table_item_mutated(&n_ok2);
        let mut funcs_post = funcs_pre;
        funcs_post.insert(n_ok2.clone(), Ok(mk_fn(2, s3)));

        let uncached_post = StageFnDigests::compute(&table_post, &funcs_post, None);
        let cached_post = StageFnDigests::compute_post_o_cached(
            &table_post,
            &funcs_post,
            &cache,
            &[(
                Some(Hash128::of(b"part1")),
                vec![n_ok1.clone(), n_ok2.clone()],
            )],
            Some(&handoff),
            |_, _| None,
        );
        assert_eq!(cached_post.non_fn_digest, uncached_post.non_fn_digest);
        assert_eq!(
            cached_post.universes_digest(&live),
            uncached_post.universes_digest(&live)
        );
        assert_eq!(
            cached_post.all_universes_digest(),
            uncached_post.all_universes_digest()
        );
        assert_eq!(cached_post.exact, uncached_post.exact);
        assert_eq!(cached_post.raw_id, uncached_post.raw_id);
        assert_eq!(cached_post.local_raw_id, uncached_post.local_raw_id);

        // 3. Fail-closed: mutating a non-Fn item (`n_static`) invalidates handoff and recomputes!
        let mut table_mut_static = table_post.clone();
        table_mut_static
            .get_mut(&n_static)
            .expect("static present")
            .refs
            .insert(n_ok1);
        let mut handoff_mut = handoff.clone();
        handoff_mut.note_table_item_mutated(&n_static);
        let uncached_mut = StageFnDigests::compute(&table_mut_static, &funcs_post, None);
        let cached_mut = StageFnDigests::compute_post_o_cached(
            &table_mut_static,
            &funcs_post,
            &cache,
            &[],
            Some(&handoff_mut),
            |_, _| None,
        );
        assert_ne!(cached_mut.non_fn_digest, cached_post.non_fn_digest);
        assert_eq!(cached_mut.non_fn_digest, uncached_mut.non_fn_digest);

        // 4. Fail-closed: an `Ok` fn becoming `Err(Decline)` without calling
        //    `note_table_item_mutated` MUST still invalidate handoff via `ok_fn_count`/`declined_fns`!
        let mut funcs_declined = funcs_post;
        funcs_declined.insert(n_ok2.clone(), Err(decline));
        let uncached_decl = StageFnDigests::compute(&table_post, &funcs_declined, None);
        let cached_decl = StageFnDigests::compute_post_o_cached(
            &table_post,
            &funcs_declined,
            &cache,
            &[],
            Some(&handoff),
            |_, _| None,
        );
        assert_ne!(cached_decl.non_fn_digest, cached_post.non_fn_digest);
        assert_eq!(cached_decl.non_fn_digest, uncached_decl.non_fn_digest);
        assert!(cached_decl.is_declined(&n_ok2));
        let _ = t_u32;
    }

    #[test]
    fn native_types_ssa_binding_hits_across_unrelated_cgu_string_churn_and_fails_closed_on_referenced_id_shift(
    ) {
        let (mut ins1, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_used = ins1.intern_str("HashMap_helper");
        let _s_other_v1 = ins1.intern_str("Compile Rust to native ESM");
        let arc1 = Arc::new(ins1.clone());

        // Warm CGU with an unrelated string appended after `s_used` (changes full CGU `raw_ins`,
        // keeps `s_used` resolving identically!).
        let mut ins2 = ins1.clone();
        let _s_extra = ins2.intern_str("Compile Rust to native ESM (v2)");
        let arc2 = Arc::new(ins2);

        // Shifted CGU where `s_used` now resolves to a DIFFERENT string!
        let (mut ins_shifted, ..) = mk_basic_interns();
        let _s_collision = ins_shifted.intern_str("BTreeMap_WRONG_STRING");
        assert_eq!(
            _s_collision, s_used,
            "shifted string must occupy the exact same StrId slot as s_used"
        );
        let arc_shifted = Arc::new(ins_shifted);

        let fn_name = JsName::new("map_insert_ssa".to_owned());
        let ssa_vf: VerifiedFunc<PreAbi> = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 707,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_u32],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let _p = b.param(t_u32, OriginId(0));
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(s_used)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
                .into_verified::<PreAbi>(&arc1.types)
                .expect("valid ssa_func")
        };

        let item1 = mk_item(fn_name.as_str(), Arc::clone(&arc1));
        let item2 = mk_item(fn_name.as_str(), Arc::clone(&arc2));
        let item_shifted = mk_item(fn_name.as_str(), Arc::clone(&arc_shifted));

        let cache = PostOB1MemCache::new();
        let env = Hash128::of(b"nt_binding_env");
        let ex1 = Hash128::of(b"input_exact_1");
        let ex2 = Hash128::of(b"input_exact_2");
        let exact_map1 = BTreeMap::from([(fn_name.clone(), ex1)]);
        let exact_map2 = BTreeMap::from([(fn_name.clone(), ex2)]);
        let equiv_map = BTreeMap::from([(fn_name.clone(), Hash128::of(b"eq_same"))]);

        let mut outcome = ReprOutcome::default();
        outcome.ssa_bodies.insert(fn_name.clone(), ssa_vf);
        cache.insert_native_types(
            env,
            Arc::new(exact_map1.clone()),
            Arc::new(equiv_map.clone()),
            |n, vf| {
                Some(compute_func_interns_binding_hash(
                    n,
                    vf.as_func(),
                    &item1,
                    &arc1,
                    ex1,
                ))
            },
            Arc::new(outcome),
        );

        // 1. Unrelated CGU string churn (`arc2`, different `raw_ins`) MUST HIT!
        assert!(
            cache
                .probe_native_types(
                    env,
                    &exact_map1,
                    |n, vf| {
                        Some(compute_func_interns_binding_hash(
                            n,
                            vf.as_func(),
                            &item2,
                            &arc2,
                            ex1,
                        ))
                    },
                    |_| None,
                )
                .is_some(),
            "native_types ssa_bodies binding must hit across unrelated CGU string churn"
        );

        // 2. Shifted `StrId` referenced by `ssa_func` MUST FAIL CLOSED!
        assert!(
            cache
                .probe_native_types(
                    env,
                    &exact_map1,
                    |n, vf| {
                        Some(compute_func_interns_binding_hash(
                            n,
                            vf.as_func(),
                            &item_shifted,
                            &arc_shifted,
                            ex1,
                        ))
                    },
                    |_| None,
                )
                .is_none(),
            "native_types ssa_bodies binding must fail closed when a referenced StrId shifts"
        );

        // 3. Edited input function (`ex2 != ex1`, even if equiv matched) MUST FAIL CLOSED!
        assert!(
            cache
                .probe_native_types(
                    env,
                    &exact_map2,
                    |n, vf| {
                        Some(compute_func_interns_binding_hash(
                            n,
                            vf.as_func(),
                            &item1,
                            &arc1,
                            ex2,
                        ))
                    },
                    |_| Some(equiv_map[&fn_name]),
                )
                .is_none(),
            "native_types ssa_bodies binding must fail closed when input function exact changes"
        );
    }

    #[test]
    fn promote_symbol_once_validator_handles_unchanged_and_replaced_interns_fail_closed() {
        let (mut ins1, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_sym = ins1.intern_str("mires.host.init");
        let s_fn_str = ins1.intern_str("used_by_fn");
        let arc1 = Arc::new(ins1.clone());

        let mut ins2 = ins1.clone();
        let _unrelated = ins2.intern_str("unrelated_cgu_churn_v2");
        let arc2 = Arc::new(ins2);

        let (mut ins_shifted, ..) = mk_basic_interns();
        let _wrong_sym = ins_shifted.intern_str("WRONG_SECTION");
        let _same_fn_str = ins_shifted.intern_str("used_by_fn");
        let arc_shifted = Arc::new(ins_shifted);

        let fn_name = JsName::new("sym_once_user".to_owned());
        let mk_str_fn = |sid: StrId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 811,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };

        let input_fn = mk_str_fn(s_fn_str);
        let promoted_vf: VerifiedFunc<PreAbi> = mk_str_fn(s_sym)
            .into_verified::<PreAbi>(&arc1.types)
            .expect("valid promoted fn");

        let table1 = BTreeMap::from([(
            fn_name.clone(),
            mk_item(fn_name.as_str(), Arc::clone(&arc1)),
        )]);
        let table2 = BTreeMap::from([(
            fn_name.clone(),
            mk_item(fn_name.as_str(), Arc::clone(&arc2)),
        )]);
        let table_shifted = BTreeMap::from([(
            fn_name.clone(),
            mk_item(fn_name.as_str(), Arc::clone(&arc_shifted)),
        )]);
        let funcs: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(fn_name.clone(), Ok(input_fn))]);

        let d1 = StageFnDigests::compute(&table1, &funcs, None);
        let d2 = StageFnDigests::compute(&table2, &funcs, None);
        let d_shifted = StageFnDigests::compute(&table_shifted, &funcs, None);

        // Case 1: `ins_opt == None` (interns untouched): hits across unrelated CGU churn (`d2`),
        // fails closed when `s_sym` referenced by `promoted_vf` shifts (`d_shifted`).
        let binding1 = compute_func_interns_binding_hash(
            &fn_name,
            promoted_vf.as_func(),
            &table1[&fn_name],
            &arc1,
            d1.exact_of(&fn_name).expect("exact"),
        );
        let entry_no_ins = CachedPromoteSymbolOnceResult {
            modified_funcs: BTreeMap::from([(
                fn_name.clone(),
                (Arc::new(promoted_vf.clone()), None, BTreeSet::new()),
            )]),
            touched_input_local_raw_hashes: BTreeMap::from([(
                fn_name.clone(),
                d1.local_raw_of(&fn_name).expect("lraw"),
            )]),
            touched_input_raw_hashes: BTreeMap::new(),
            touched_output_binding_hashes: BTreeMap::from([(fn_name.clone(), binding1)]),
        };
        assert!(validate_promote_symbol_once_entry(
            &entry_no_ins,
            &table1,
            &d1
        ));
        assert!(
            validate_promote_symbol_once_entry(&entry_no_ins, &table2, &d2),
            "unchanged-interns promote_symbol_once entry must hit across unrelated CGU string churn"
        );
        assert!(
            !validate_promote_symbol_once_entry(&entry_no_ins, &table_shifted, &d_shifted),
            "unchanged-interns promote_symbol_once entry must fail closed when output StrId shifts"
        );

        // Case 2: `ins_opt == Some(cached_arc)`:
        // - non-`Decoded` item (`SummaryOnly`) hits across unrelated CGU string churn when
        //   `local_raw` matches, while
        // - `LinkJir::Decoded` fails closed when `raw_id` changes (protects `Body::Function` from
        //   disagreeing with `cached_arc`).
        let entry_with_ins = CachedPromoteSymbolOnceResult {
            modified_funcs: BTreeMap::from([(
                fn_name.clone(),
                (
                    Arc::new(promoted_vf),
                    Some(Arc::clone(&arc1)),
                    BTreeSet::new(),
                ),
            )]),
            touched_input_local_raw_hashes: BTreeMap::from([(
                fn_name.clone(),
                d1.local_raw_of(&fn_name).expect("lraw"),
            )]),
            touched_input_raw_hashes: BTreeMap::from([(
                fn_name.clone(),
                d1.raw_of(&fn_name).expect("raw"),
            )]),
            touched_output_binding_hashes: BTreeMap::new(),
        };
        assert!(validate_promote_symbol_once_entry(
            &entry_with_ins,
            &table1,
            &d1
        ));
        assert!(
            validate_promote_symbol_once_entry(&entry_with_ins, &table2, &d2),
            "non-Decoded item with matching local_raw hits across unrelated CGU string churn"
        );
        let mk_decoded = |base: &LinkItem, arc: Arc<Interns>| {
            use mires_object::index_vec::IndexVec;
            use mires_object::jir::semantic::{BasicBlock, FnBody, Local, LocalRole, Terminator};
            let mut locals = IndexVec::new();
            locals.push(Local {
                role: LocalRole::Return,
                ty: t_ref_str,
            });
            let mut blocks = IndexVec::new();
            blocks.push(BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            });
            let body = Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 811,
                    },
                    instantiation: 0,
                },
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
                locals,
                blocks,
            });
            let mut cloned = base.clone();
            let summary = cloned
                .jir
                .summary()
                .cloned()
                .map(Arc::new)
                .expect("summary");
            cloned.jir = LinkJir::Decoded {
                summary,
                object: None,
                linked_interns: Some(arc),
                body: Box::new(body),
                origins: None,
            };
            cloned
        };
        let table1_dec = BTreeMap::from([(
            fn_name.clone(),
            mk_decoded(&table1[&fn_name], Arc::clone(&arc1)),
        )]);
        let table2_dec = BTreeMap::from([(
            fn_name.clone(),
            mk_decoded(&table2[&fn_name], Arc::clone(&arc2)),
        )]);
        let d1_dec = StageFnDigests::compute(&table1_dec, &funcs, None);
        let d2_dec = StageFnDigests::compute(&table2_dec, &funcs, None);
        let entry_with_ins_dec = CachedPromoteSymbolOnceResult {
            modified_funcs: entry_with_ins.modified_funcs,
            touched_input_local_raw_hashes: BTreeMap::from([(
                fn_name.clone(),
                d1_dec.local_raw_of(&fn_name).expect("lraw"),
            )]),
            touched_input_raw_hashes: BTreeMap::from([(
                fn_name.clone(),
                d1_dec.raw_of(&fn_name).expect("raw"),
            )]),
            touched_output_binding_hashes: BTreeMap::new(),
        };
        assert!(validate_promote_symbol_once_entry(
            &entry_with_ins_dec,
            &table1_dec,
            &d1_dec
        ));
        assert!(
            !validate_promote_symbol_once_entry(&entry_with_ins_dec, &table2_dec, &d2_dec),
            "Decoded item with replaced interns must fail closed when raw_id shifts"
        );
        let _ = t_u32;
    }

    #[test]
    fn advance_to_post_abi_cached_skips_unchanged_declined_fns_and_matches_uncached() {
        let (interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let arc = Arc::new(interns);
        let n_ok = JsName::new("ok_abi_fn".to_owned());
        let n_clone = JsName::new("ok_abi_fn$bs".to_owned());
        let n_decl = JsName::new("declined_abi_fn".to_owned());
        let decline = Decline::catalog()[0].clone();

        let mk_id_fn = |hash: u64| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
            b.finish()
        };

        let table_post_o = BTreeMap::from([
            (n_ok.clone(), mk_item(n_ok.as_str(), Arc::clone(&arc))),
            (n_decl.clone(), mk_item(n_decl.as_str(), Arc::clone(&arc))),
        ]);
        let funcs_post_o: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (n_ok.clone(), Ok(mk_id_fn(1))),
            (n_decl.clone(), Err(decline.clone())),
        ]);
        let cache = PostOB1MemCache::new();
        let post_o = StageFnDigests::compute_post_o_cached(
            &table_post_o,
            &funcs_post_o,
            &cache,
            &[(Some(Hash128::of(b"abi_part")), vec![n_ok.clone()])],
            None,
            |_, _| None,
        );
        assert!(post_o.is_declined(&n_decl));

        // Advance to Post-ABI adding `n_clone` while `n_decl` stays `Err(Decline)` (excluded from
        // `to_compute` just as `collect_post_abi_dirty_groups` now does!).
        let mut table_abi = table_post_o;
        table_abi.insert(n_clone.clone(), mk_item(n_clone.as_str(), Arc::clone(&arc)));
        let mut funcs_abi = funcs_post_o;
        funcs_abi.insert(n_clone.clone(), Ok(mk_id_fn(2)));

        let live: BTreeSet<JsName> = table_abi.keys().cloned().collect();
        let untracked_dirty = BTreeSet::from([n_clone]);
        let advanced = post_o.advance_to_post_abi_cached(
            &table_abi,
            &funcs_abi,
            &cache,
            &[],
            &untracked_dirty,
        );
        let uncached_abi = StageFnDigests::compute(&table_abi, &funcs_abi, None);
        assert_eq!(advanced.exact, uncached_abi.exact);
        assert_eq!(advanced.raw_id, uncached_abi.raw_id);
        assert_eq!(advanced.local_raw_id, uncached_abi.local_raw_id);
        assert_eq!(advanced.non_fn_digest, uncached_abi.non_fn_digest);
        assert_eq!(
            advanced.universes_digest(&live),
            uncached_abi.universes_digest(&live)
        );
        assert_eq!(
            advanced.all_universes_digest(),
            uncached_abi.all_universes_digest()
        );
        assert!(advanced.is_declined(&n_decl));

        // Fail-closed: transitioning `n_ok` from `Ok` to `Err(Decline)` MUST recompute `non_fn_digest`!
        let mut funcs_ok_to_err = funcs_abi;
        funcs_ok_to_err.insert(n_ok.clone(), Err(decline));
        let advanced_err = advanced.advance_to_post_abi_cached(
            &table_abi,
            &funcs_ok_to_err,
            &cache,
            &[],
            &BTreeSet::from([n_ok.clone()]),
        );
        let uncached_err = StageFnDigests::compute(&table_abi, &funcs_ok_to_err, None);
        assert_eq!(advanced_err.non_fn_digest, uncached_err.non_fn_digest);
        assert!(advanced_err.is_declined(&n_ok));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Run 1 Cold -> Run 2 Warm test exercising all 10 B1 snapshots plus react_memo_equiv"
    )]
    fn vite_react_app_cold_to_warm_display_text_edit_hits_all_post_o_snapshots_on_run2() {
        // Mimics the exact `vite-react-app` Run 1 (Cold) -> Run 2 (1-line display-text edit
        // `"Compile Rust to native ESM"` -> `"Compile Rust to native ESM (v2)"`) transition with:
        // - Unspecialized raw `obj.interns()` on unreachable items (`sentinel_none = None`)
        // - `enum_repr`-specialized `Arc<Interns>` on live items (`sentinel_none = Some("NONE")`)
        // - A smaller merged subset `Arc<Interns>` created by `phase_o_partial_hit` on Run 2!
        let (mut raw_ins, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_raw_ext = raw_ins.intern_str("ext$Component");
        let arc_raw = Arc::new(raw_ins.clone());

        let mut spec_ins_v1 = raw_ins.clone();
        spec_ins_v1.types.set_sentinel_none(Some("NONE".to_owned()));
        let s_txt_v1 = spec_ins_v1.intern_str("Compile Rust to native ESM");
        let s_stable = spec_ins_v1.intern_str("stable_helper");
        let arc_spec_v1 = Arc::new(spec_ins_v1.clone());

        let mut spec_ins_v2 = spec_ins_v1.clone();
        let s_txt_v2 = spec_ins_v2.intern_str("Compile Rust to native ESM (v2)");
        let arc_spec_v2 = Arc::new(spec_ins_v2);

        // Smaller subset `Arc<Interns>` for caller `App` after `phase_o_partial_hit` on Run 2:
        // same `sentinel_none = Some("NONE")`, subset of `TypeTable` entries!
        let (mut partial_ins, ..) = mk_basic_interns();
        partial_ins.types.set_sentinel_none(Some("NONE".to_owned()));
        let s_stable_partial = partial_ins.intern_str("stable_helper");
        let arc_partial = Arc::new(partial_ins);

        let mk_str_fn = |hash: u64, sid: StrId| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };

        let n_todos = JsName::new("initial_todos".to_owned());
        let n_app = JsName::new("App".to_owned());
        let n_ext = JsName::new("ext_non_fn".to_owned());

        let mut ext_item = mk_item(n_ext.as_str(), Arc::clone(&arc_raw));
        ext_item.kind = ItemKind::Static;
        let _ = (s_raw_ext, t_u32);

        // RUN 1 (COLD): `App` & `initial_todos` share `arc_spec_v1`; `ext_non_fn` has `arc_raw`.
        let table_r1 = BTreeMap::from([
            (
                n_todos.clone(),
                mk_item(n_todos.as_str(), Arc::clone(&arc_spec_v1)),
            ),
            (
                n_app.clone(),
                mk_item(n_app.as_str(), Arc::clone(&arc_spec_v1)),
            ),
            (n_ext.clone(), ext_item.clone()),
        ]);
        let funcs_r1: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (n_todos.clone(), Ok(mk_str_fn(1, s_txt_v1))),
            (n_app.clone(), Ok(mk_str_fn(2, s_stable))),
        ]);

        // RUN 2 (WARM 1-line edit): `initial_todos` has `arc_spec_v2` + edited display text;
        // `App` gets smaller merged `arc_partial` (`phase_o_partial_hit`); `ext_non_fn` unchanged.
        let table_r2 = BTreeMap::from([
            (
                n_todos.clone(),
                mk_item(n_todos.as_str(), Arc::clone(&arc_spec_v2)),
            ),
            (
                n_app.clone(),
                mk_item(n_app.as_str(), Arc::clone(&arc_partial)),
            ),
            (n_ext.clone(), ext_item),
        ]);
        let funcs_r2: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (n_todos.clone(), Ok(mk_str_fn(1, s_txt_v2))),
            (n_app.clone(), Ok(mk_str_fn(2, s_stable_partial))),
        ]);

        let live = BTreeSet::from([n_todos, n_app, n_ext]);
        let cache = PostOB1MemCache::new();

        let mut d1 = StageFnDigests::compute(&table_r1, &funcs_r1, None);
        let d2 = StageFnDigests::compute(&table_r2, &funcs_r2, None);

        assert_eq!(
            d1.non_fn_digest, d2.non_fn_digest,
            "Run 1 Cold -> Run 2 Warm non_fn_digest must match"
        );
        assert_eq!(
            d1.universes_digest(&live),
            d2.universes_digest(&live),
            "Run 1 Cold -> Run 2 Warm live universes_digest must match across mixed headers + partial-hit subset"
        );
        assert_eq!(
            d1.all_universes_digest(),
            d2.all_universes_digest(),
            "Run 1 Cold -> Run 2 Warm all_universes_digest must match across mixed headers + partial-hit subset"
        );

        let env_all = d1.all_universes_digest();
        let env_live = d1.universes_digest(&live);
        let eq1 = d1.get_or_compute_all_equiv_cached(&table_r1, &funcs_r1, Some(&cache));
        let eq1_dso = d1.get_or_compute_all_equiv_dso_cached(&table_r1, &funcs_r1, Some(&cache));

        // Insert representative B1 snapshots on Run 1 (Cold).
        cache.insert_post_o_heap(
            env_all,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1),
            CachedPostOHeapResult {
                byte_views: ByteViewPlan::default(),
                analysis: HeapAnalysis {
                    plan: crate::analysis::heap::HeapPlan::default(),
                    typed_heap_mode: crate::analysis::heap::TypedHeapMode::Off,
                    plain_box_only: false,
                    windowed_chunk_slice_params: BTreeMap::new(),
                    has_int_to_ptr: false,
                },
                post_o_str_prov: None,
                smi_u32_fields: BTreeSet::new(),
                split_i64_fields: BTreeSet::new(),
            },
        );
        cache.insert_dead_static_once(
            env_live,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1_dso),
            CachedDeadStaticOnceResult {
                modified_funcs: BTreeMap::new(),
                touched_input_local_raw_hashes: BTreeMap::new(),
                touched_output_binding_hashes: BTreeMap::new(),
            },
        );
        cache.insert_promote_symbol_once(
            env_live,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1_dso),
            CachedPromoteSymbolOnceResult {
                modified_funcs: BTreeMap::new(),
                touched_input_local_raw_hashes: BTreeMap::new(),
                touched_input_raw_hashes: BTreeMap::new(),
                touched_output_binding_hashes: BTreeMap::new(),
            },
        );
        cache.insert_prune_drops(
            env_all,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1),
            CachedPruneDropsResult {
                modified_funcs: BTreeMap::new(),
                touched_input_local_raw_hashes: BTreeMap::new(),
            },
        );
        cache.insert_utf16_str(
            env_live,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1),
            Utf16StrPlan::default(),
        );
        cache.insert_host_str_region(
            env_all,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1),
            HostStrRegion::Disabled,
        );
        cache.insert_flat_i64(
            env_live,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1),
            FlatI64ArrayPlan::default(),
        );
        cache.insert_flat_fields(
            env_live,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1),
            FlatFieldsPlan::default(),
        );
        cache.insert_field_effects(
            env_live,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1),
            Arc::new(FieldEffects::default()),
        );
        cache.insert_soa_plan(
            env_live,
            Arc::clone(&d1.exact),
            Arc::clone(&eq1),
            SoaPlan::default(),
        );

        // Probe EVERY B1 snapshot on Run 2 (Warm 1-line edit) -> ALL MUST HIT!
        let env_all_r2 = d2.all_universes_digest();
        let env_live_r2 = d2.universes_digest(&live);
        assert!(cache
            .probe_post_o_heap(env_all_r2, &d2.exact, |n| {
                d2.equiv_for_fn(n, &table_r2, &funcs_r2)
            })
            .is_some());
        assert!(cache
            .probe_dead_static_once(
                env_live_r2,
                &d2.exact,
                |n| d2.local_raw_of(n),
                |n, f| {
                    let item = table_r2.get(n)?;
                    let ins = item.jir.interns()?;
                    let ex = d2.exact_of(n)?;
                    Some(compute_func_interns_binding_hash(n, f, item, ins, ex))
                },
                |n| d2.equiv_for_fn_dso(n, &table_r2, &funcs_r2),
            )
            .is_some());
        assert!(cache
            .probe_promote_symbol_once(
                env_live_r2,
                &d2.exact,
                |entry| validate_promote_symbol_once_entry(entry, &table_r2, &d2),
                |n| d2.equiv_for_fn_dso(n, &table_r2, &funcs_r2),
            )
            .is_some());
        assert!(cache
            .probe_prune_drops(
                env_all_r2,
                &d2.exact,
                |n| d2.local_raw_of(n),
                |n| d2.equiv_for_fn(n, &table_r2, &funcs_r2),
            )
            .is_some());
        assert!(cache
            .probe_utf16_str(env_live_r2, &d2.exact, |n| {
                d2.equiv_for_fn(n, &table_r2, &funcs_r2)
            })
            .is_some());
        assert!(cache
            .probe_host_str_region(env_all_r2, &d2.exact, |n| {
                d2.equiv_for_fn(n, &table_r2, &funcs_r2)
            })
            .is_some());
        assert!(cache
            .probe_flat_i64(env_live_r2, &d2.exact, |n| {
                d2.equiv_for_fn(n, &table_r2, &funcs_r2)
            })
            .is_some());
        assert!(cache
            .probe_flat_fields(env_live_r2, &d2.exact, |n| {
                d2.equiv_for_fn(n, &table_r2, &funcs_r2)
            })
            .is_some());
        assert!(cache
            .probe_field_effects(env_live_r2, &d2.exact, |n| {
                d2.equiv_for_fn(n, &table_r2, &funcs_r2)
            })
            .is_some());
        assert!(cache
            .probe_soa_plan(env_live_r2, &d2.exact, |n| {
                d2.equiv_for_fn(n, &table_r2, &funcs_r2)
            })
            .is_some());

        // React display-text equivalence digest (`b1_react_memo` Layer-1 equiv) MUST ALSO MATCH!
        let prog_eq_r1 = d1.program_react_equiv_digest(
            &live,
            &table_r1,
            &funcs_r1,
            Some(&cache),
            &BTreeMap::new(),
        );
        let prog_eq_r2 = d2.program_react_equiv_digest(
            &live,
            &table_r2,
            &funcs_r2,
            Some(&cache),
            &BTreeMap::new(),
        );
        assert_eq!(
            prog_eq_r1, prog_eq_r2,
            "Run 1 Cold -> Run 2 Warm React display-text edit must hit react_memo_equiv on Run 2"
        );
    }

    #[test]
    fn part_post_o_digests_caches_raw_object_and_mixed_arc_partitions_fail_closed() {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::codec::Codec;
        use mires_object::jir::hash::HashAlgorithm;
        use mires_object::jir::semantic::{BasicBlock, FnBody, Local, LocalRole, Terminator};
        use mires_object::jir::JIR_SCHEMA;
        use mires_object::object::{Header, ItemInput, ItemInputBody, ItemMeta, Writer};

        let build_obj = |extra_str: &str| {
            let (mut ins, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
            let _s = ins.intern_str(extra_str);
            let s_origin = ins.intern_str("demo::raw_obj");
            let mk_id = |h: u64| ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: h,
                },
                instantiation: 0,
            };
            let mut locals = IndexVec::new();
            locals.push(Local {
                role: LocalRole::Return,
                ty: t_u32,
            });
            let mut blocks = IndexVec::new();
            blocks.push(BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            });
            let fn_body = Body::Function(FnBody {
                item: mk_id(1),
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
                locals,
                blocks,
            });
            let fn_name = JsName::new("raw_obj_fn".to_owned());
            let mut writer = Writer::new(
                Header {
                    jir_schema: JIR_SCHEMA,
                    rustc_version_hash: 1,
                    data_layout: String::new(),
                    crate_name: "raw_obj_crate".to_owned(),
                    codec: Codec::None,
                    hash: HashAlgorithm::SipHash13x128,
                },
                ins.clone(),
            );
            let empty_origins = OriginTable::empty(s_origin);
            writer.push_item(ItemInput {
                key: SemanticKey {
                    link_name: fn_name.clone(),
                    item: Some(fn_body.item()),
                },
                body: ItemInputBody::Available {
                    body: &fn_body,
                    origins: &empty_origins,
                },
                deps: Vec::new(),
                kind: ItemKind::Fn,
                linkage: Linkage::internal(),
                meta: ItemMeta {
                    debug_path: "demo::raw_obj_fn".to_owned(),
                    dts: None,
                    allocator_provider: AllocatorProvider::Default,
                    zombies: Vec::new(),
                },
            });
            let bytes = writer.finish(&BTreeMap::new());
            let raw_obj = mires_object::object::read(&bytes)
                .expect("read obj")
                .expect("valid magic");
            let (object, tables) = raw_obj.into_parts();
            let summary = Arc::new(tables.records[0].summary.clone());
            let mut b = FuncBuilder::new(
                mk_id(1),
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            (
                fn_name,
                Arc::new(object),
                summary,
                fn_body,
                Arc::new(ins),
                b.finish(),
            )
        };

        let (n_raw, obj1, sum1, body1, arc_ins1, ssa_fn) = build_obj("cgu_v1");
        let (_n_raw2, obj2, sum2, body2, _arc_ins2, _ssa_fn2) = build_obj("cgu_v2_changed_interns");
        let n_arc = JsName::new("arc_fn".to_owned());

        let mk_raw_item = |obj: Arc<mires_object::object::Object>,
                           summary: Arc<mires_object::jir::summary::ItemSummary>,
                           body: Body| LinkItem {
            name: n_raw.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            linkage: Linkage::internal(),
            refs: BTreeSet::new(),
            debug_path: "demo::raw_obj_fn".to_owned(),
            crate_name: "raw_obj_crate".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            synthesized: None,
            allocator_provider: AllocatorProvider::Default,
            zombies: Vec::new(),
            jir: LinkJir::Decoded {
                summary,
                object: Some(obj),
                linked_interns: None,
                body: Box::new(body),
                origins: None,
            },
        };

        let table1 = BTreeMap::from([
            (n_raw.clone(), mk_raw_item(obj1, sum1, body1)),
            (
                n_arc.clone(),
                mk_item(n_arc.as_str(), Arc::clone(&arc_ins1)),
            ),
        ]);
        let table2 = BTreeMap::from([
            (n_raw.clone(), mk_raw_item(obj2, sum2, body2)),
            (
                n_arc.clone(),
                mk_item(n_arc.as_str(), Arc::clone(&arc_ins1)),
            ),
        ]);
        let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (n_raw.clone(), Ok(ssa_fn.clone())),
            (n_arc.clone(), Ok(ssa_fn)),
        ]);

        let cache = PostOB1MemCache::new();
        let part_key = Hash128::of(b"mixed_raw_and_arc_part");
        let groups = vec![(Some(part_key), vec![n_raw.clone(), n_arc])];

        // Cold compute must populate `part_post_o_digests` even though `n_raw` has `linked_interns == None`!
        let d1 = StageFnDigests::compute_post_o_cached(
            &table1,
            &funcs,
            &cache,
            &groups,
            None,
            |_, _| None,
        );
        let uncached1 = StageFnDigests::compute(&table1, &funcs, None);
        assert_eq!(d1.exact, uncached1.exact);
        assert_eq!(d1.raw_id, uncached1.raw_id);
        assert!(
            cache.get_part_post_o_digests_batch(&[part_key])[0].is_some(),
            "partition mixing RawObject (linked_interns=None) and SharedArc must be cached in part_post_o_digests"
        );

        // Warm hit on identical `table1`: bit-identical!
        let d1_warm = StageFnDigests::compute_post_o_cached(
            &table1,
            &funcs,
            &cache,
            &groups,
            None,
            |_, _| None,
        );
        assert_eq!(d1_warm.raw_id, uncached1.raw_id);
        assert_eq!(
            d1_warm.all_universes_digest(),
            uncached1.all_universes_digest()
        );

        // Fail-closed: same `part_key`, but `obj2` has a different `SectionId::Interns` checksum!
        let d2 = StageFnDigests::compute_post_o_cached(
            &table2,
            &funcs,
            &cache,
            &groups,
            None,
            |_, _| None,
        );
        let uncached2 = StageFnDigests::compute(&table2, &funcs, None);
        assert_ne!(
            d2.raw_of(&n_raw),
            d1.raw_of(&n_raw),
            "RawObject interns checksum mismatch must fail closed and reflect new raw_ins"
        );
        assert_eq!(d2.raw_id, uncached2.raw_id);
        assert_eq!(d2.all_universes_digest(), uncached2.all_universes_digest());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive positive and negative soundness matrix for float and Complex<f64> equiv relaxations"
    )]
    fn non_react_equiv_float_and_complex_signal_relaxations_and_negative_guards() {
        let mut interns = Interns::new();
        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_f32 = TypeId(3);
        let t_f64 = TypeId(4);
        let t_complex = TypeId(5);
        let t_ptr_complex = TypeId(6);
        let t_ref_complex = TypeId(7);
        let t_mixed = TypeId(8);
        let t_mut_vec = TypeId(9);
        let s_complex = interns.intern_str("Complex");
        let s_re = interns.intern_str("re");
        let s_im = interns.intern_str("im");
        let s_mixed = interns.intern_str("Mixed");
        let s_sin = interns.intern_str("sinf64");
        let s_cos = interns.intern_str("cosf64");
        let s_transmute = interns.intern_str("transmute");
        let s_write_via_move = interns.intern_str("write_via_move");
        let s_copy_no = interns.intern_str("copy_nonoverlapping");
        let s_tan_foreign = interns.intern_str("__mires_math_tan");
        let s_vec_push = interns.intern_str("vec_push_complex");
        let s_host_log = interns.intern_str("mires.host.extern");
        let b_host = interns.intern_bytes(b"console.log");
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        let align1 = std::num::NonZeroU64::new(1).expect("non-zero");
        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, align1),
            js: JsFacts::plain(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_f32,
            name: None,
            kind: TypeKind::Float(FloatWidth::F32),
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(t_f32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(FloatWidth::F64),
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts::plain(t_f64),
        });
        interns.types.insert(TypeDescriptor {
            id: t_complex,
            name: Some(s_complex),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                args: vec![t_f64],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_complex,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_re),
                            ty: t_f64,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_im),
                            ty: t_f64,
                            offset: 8,
                        },
                    ]
                    .into(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts::plain(t_complex),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ptr_complex,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_complex,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(t_ptr_complex),
        });
        interns.types.insert(TypeDescriptor {
            id: t_ref_complex,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_complex,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(t_ref_complex),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mixed,
            name: Some(s_mixed),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_mixed,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_re),
                            ty: t_f64,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_im),
                            ty: t_u32,
                            offset: 8,
                        },
                    ]
                    .into(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts::plain(t_mixed),
        });
        interns.types.insert(TypeDescriptor {
            id: t_mut_vec,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_complex,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts::plain(t_mut_vec),
        });
        let interns = Arc::new(interns);
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 500,
            },
            instantiation: 0,
        };
        let fname = JsName::new("harmonic_signal".to_owned());
        let item = mk_item(fname.as_str(), Arc::clone(&interns));
        let eq =
            |f: &Func| compute_non_react_equiv_hash(&fname, &item, f, &interns, test_hash(b"t"));

        // 1. Positive: `F2 as f64` -> `sinf64`/`cosf64` -> `Foreign(__mires_math_tan)` ->
        //    float `Div` -> `Complex<f64>` -> `VecPush`, `WriteViaMove`, `StoreThrough`,
        //    `CopyNonOverlapping(&Complex<f64>, dst, 1)`.
        let build_signal = |f2_usize: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_mut_vec, t_ptr_complex, t_f64],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let vec_ref = b.param(t_mut_vec, OriginId(0));
            let dst_ptr = b.param(t_ptr_complex, OriginId(0));
            let theta = b.param(t_f64, OriginId(0));
            let f2_int = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: f2_usize,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let f2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::IntToFloat,
                    v: f2_int,
                    from: t_u32,
                    to: t_f64,
                },
                t_f64,
                OriginId(0),
            );
            let angle = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: f2,
                    r: theta,
                    ty: t_f64,
                },
                t_f64,
                OriginId(0),
            );
            let s2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_sin,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![angle],
                    track_caller: CallerLocation::None,
                },
                t_f64,
                OriginId(0),
            );
            let c2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_cos,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![angle],
                    track_caller: CallerLocation::None,
                },
                t_f64,
                OriginId(0),
            );
            let tan_v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 1,
                        },
                        symbol: s_tan_foreign,
                    },
                    args: vec![s2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_f64,
                OriginId(0),
            );
            let re = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Div,
                    l: tan_v,
                    r: f2,
                    ty: t_f64,
                },
                t_f64,
                OriginId(0),
            );
            let cplx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_complex,
                    variant: 0,
                    active_field: None,
                    fields: vec![re, c2],
                },
                t_complex,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_vec_push,
                    },
                    args: vec![vec_ref, cplx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecPush),
                },
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_write_via_move,
                    types: vec![t_complex],
                    fallback: None,
                    args: vec![dst_ptr, cplx],
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough {
                    ptr: dst_ptr,
                    v: cplx,
                },
                OriginId(0),
            );
            let cell = b.cell(t_complex, false, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: cplx },
                OriginId(0),
            );
            let src_ref = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_complex,
                OriginId(0),
            );
            let one = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_copy_no,
                    types: vec![t_complex],
                    fallback: None,
                    args: vec![src_ref, dst_ptr, one],
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_eq!(
            eq(&build_signal(17)),
            eq(&build_signal(19)),
            "build_harmonic_signal shape with F2=17 vs F2=19 must produce identical equiv hash"
        );

        // 2. Negative: special f64 / f32 values MUST NEVER be erased (`0.0`, `-0.0`, `1.0`,
        //    `-1.0`, `NaN`, `+Inf`, `-Inf`, subnormal).
        let build_f64_const = |bits: u64| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_f64],
                    result: t_f64,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_f64, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(bits),
                    width: IntWidth::W64,
                }),
                t_f64,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: p,
                    r: c,
                    ty: t_f64,
                },
                t_f64,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_eq!(
            eq(&build_f64_const(17.0_f64.to_bits())),
            eq(&build_f64_const(19.0_f64.to_bits())),
            "normal finite non-unit f64 literals must match"
        );
        let h17 = eq(&build_f64_const(17.0_f64.to_bits()));
        for special in [
            0.0_f64.to_bits(),
            (-0.0_f64).to_bits(),
            1.0_f64.to_bits(),
            (-1.0_f64).to_bits(),
            f64::NAN.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
            1u64, // smallest positive f64 subnormal
        ] {
            assert_ne!(
                eq(&build_f64_const(special)),
                h17,
                "special f64 bits {special:#x} MUST fail closed"
            );
        }
        assert_ne!(
            eq(&build_f64_const(0.0_f64.to_bits())),
            eq(&build_f64_const((-0.0_f64).to_bits())),
            "+0.0 and -0.0 MUST remain distinct"
        );

        let build_f32_const = |bits: u32| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_f32],
                    result: t_f32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_f32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(bits),
                    width: IntWidth::W32,
                }),
                t_f32,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l: p,
                    r: c,
                    ty: t_f32,
                },
                t_f32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_eq!(
            eq(&build_f32_const(17.0_f32.to_bits())),
            eq(&build_f32_const(23.0_f32.to_bits()))
        );
        assert_ne!(
            eq(&build_f32_const(1.0_f32.to_bits())),
            eq(&build_f32_const(17.0_f32.to_bits()))
        );
        assert_ne!(
            eq(&build_f32_const(1u32)),
            eq(&build_f32_const(17.0_f32.to_bits()))
        );

        // 3. Negative: `transmute(f64)`, `Host` call taking `f64`, integer `Div`, and mixed
        //    `{ f64, u32 }` struct in `StoreThrough` MUST fail closed.
        let build_transmute = |val: f64| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_f64,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(val.to_bits()),
                    width: IntWidth::W64,
                }),
                t_f64,
                OriginId(0),
            );
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_transmute,
                    types: vec![t_f64, t_f64],
                    fallback: None,
                    args: vec![c],
                    track_caller: CallerLocation::None,
                },
                t_f64,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };
        assert_ne!(eq(&build_transmute(17.0)), eq(&build_transmute(19.0)));

        let build_host_f64 = |val: f64| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(val.to_bits()),
                    width: IntWidth::W64,
                }),
                t_f64,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_host_log,
                    },
                    args: vec![c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_host)),
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(eq(&build_host_f64(17.0)), eq(&build_host_f64(19.0)));

        let build_int_div = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let q = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Div,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(q)));
            b.finish()
        };
        assert_ne!(eq(&build_int_div(17)), eq(&build_int_div(19)));

        let build_mixed_store = |tag_lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ptr_complex],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let dst = b.param(t_ptr_complex, OriginId(0));
            let f = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(2.5_f64.to_bits()),
                    width: IntWidth::W64,
                }),
                t_f64,
                OriginId(0),
            );
            let t = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: tag_lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let m = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_mixed,
                    variant: 0,
                    active_field: None,
                    fields: vec![f, t],
                },
                t_mixed,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough { ptr: dst, v: m },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(eq(&build_mixed_store(17)), eq(&build_mixed_store(19)));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive positive and negative soundness matrix for slice iter, BorrowView/VecIndex/Offset, Assert, and DSO static-ptr taint"
    )]
    fn non_react_equiv_slice_iter_borrow_index_and_assert_soundness_and_negative_guards() {
        let mut interns = Interns::new();
        let align1 = std::num::NonZeroU64::new(1).expect("non-zero");
        let align2 = std::num::NonZeroU64::new(2).expect("non-zero");
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_u8 = TypeId(3);
        let t_u16 = TypeId(4);
        let t_usize = TypeId(5);
        let t_i64 = TypeId(6);
        let t_f64 = TypeId(7);
        let t_complex = TypeId(8);
        let t_ref_complex = TypeId(9);
        let t_ptr_complex = TypeId(10);
        let t_slice_complex = TypeId(11);
        let t_ref_slice_complex = TypeId(12);
        let t_arr_usize4 = TypeId(13);
        let t_ref_arr_usize4 = TypeId(14);
        let t_mut_arr_usize4 = TypeId(15);
        let t_slice_usize = TypeId(16);
        let t_ref_slice_usize = TypeId(17);
        let t_ptr_usize = TypeId(18);
        let t_ref_usize = TypeId(19);
        let t_opt_ref_usize = TypeId(20);
        let t_ovf_tuple = TypeId(21);
        let t_slice_u8 = TypeId(22);
        let t_ref_slice_u8 = TypeId(23);
        let t_ref_u8 = TypeId(24);
        let t_slice_u16 = TypeId(25);
        let t_ref_slice_u16 = TypeId(26);
        let t_ref_u16 = TypeId(27);
        let t_slice_i64 = TypeId(28);
        let t_ref_slice_i64 = TypeId(29);
        let t_ref_i64 = TypeId(30);
        let t_arr_u8_4 = TypeId(31);
        let t_ref_arr_u8_4 = TypeId(32);
        let t_ptr_u8 = TypeId(33);
        let t_ptr_usize_mut = TypeId(34);
        let s_complex = interns.intern_str("Complex");
        let s_re = interns.intern_str("re");
        let s_im = interns.intern_str("im");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_into_iter = interns.intern_str("slice_into_iter");
        let s_vec_idx = interns.intern_str("vec_index_complex");
        let s_vec_idx_u8 = interns.intern_str("vec_index_u8");
        let s_norm = interns.intern_str("complex_norm");
        let s_round = interns.intern_str("roundf64");
        let s_fnv = interns.intern_str("fnv1a_i32");
        let s_fft_sizes = interns.intern_str("FFT_SIZES");
        let s_black_box = interns.intern_str("black_box_sizes");

        for d in [
            TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, align1),
                js: JsFacts::plain(t_unit),
            },
            TypeDescriptor {
                id: t_bool,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, align1),
                js: JsFacts::plain(t_bool),
            },
            TypeDescriptor {
                id: t_u8,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                layout: LayoutFacts::sized(1, align1),
                js: JsFacts::plain(t_u8),
            },
            TypeDescriptor {
                id: t_u16,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W16,
                },
                layout: LayoutFacts::sized(2, align2),
                js: JsFacts::plain(t_u16),
            },
            TypeDescriptor {
                id: t_usize,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_usize),
            },
            TypeDescriptor {
                id: t_i64,
                name: None,
                kind: TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W64,
                },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts::plain(t_i64),
            },
            TypeDescriptor {
                id: t_f64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts::plain(t_f64),
            },
            TypeDescriptor {
                id: t_complex,
                name: Some(s_complex),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 601,
                    },
                    args: vec![t_f64],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_complex,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_re),
                                ty: t_f64,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_im),
                                ty: t_f64,
                                offset: 8,
                            },
                        ]
                        .into(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, align8),
                js: JsFacts::plain(t_complex),
            },
            TypeDescriptor {
                id: t_ref_complex,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_complex,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ref_complex),
            },
            TypeDescriptor {
                id: t_ptr_complex,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_complex,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ptr_complex),
            },
            TypeDescriptor {
                id: t_slice_complex,
                name: None,
                kind: TypeKind::Slice(t_complex),
                layout: LayoutFacts::unsized_layout(0, align8),
                js: JsFacts::plain(t_slice_complex),
            },
            TypeDescriptor {
                id: t_ref_slice_complex,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_complex,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts::plain(t_ref_slice_complex),
            },
            TypeDescriptor {
                id: t_arr_usize4,
                name: None,
                kind: TypeKind::Array {
                    element: t_usize,
                    length: 4,
                },
                layout: LayoutFacts::sized(16, align4),
                js: JsFacts::plain(t_arr_usize4),
            },
            TypeDescriptor {
                id: t_ref_arr_usize4,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_arr_usize4,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ref_arr_usize4),
            },
            TypeDescriptor {
                id: t_mut_arr_usize4,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_arr_usize4,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_mut_arr_usize4),
            },
            TypeDescriptor {
                id: t_slice_usize,
                name: None,
                kind: TypeKind::Slice(t_usize),
                layout: LayoutFacts::unsized_layout(0, align4),
                js: JsFacts::plain(t_slice_usize),
            },
            TypeDescriptor {
                id: t_ref_slice_usize,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_usize,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts::plain(t_ref_slice_usize),
            },
            TypeDescriptor {
                id: t_ptr_usize,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_usize,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ptr_usize),
            },
            TypeDescriptor {
                id: t_ptr_usize_mut,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_usize,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ptr_usize_mut),
            },
            TypeDescriptor {
                id: t_ref_usize,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_usize,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ref_usize),
            },
            TypeDescriptor {
                id: t_opt_ref_usize,
                name: Some(s_some),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 602,
                    },
                    args: vec![t_ref_usize],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: vec![
                            mires_object::jir::types::VariantDescriptor {
                                name: s_none,
                                logical_discr: 0,
                                fields: Vec::new().into(),
                            },
                            mires_object::jir::types::VariantDescriptor {
                                name: s_some,
                                logical_discr: 1,
                                fields: vec![FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: t_ref_usize,
                                    offset: 0,
                                }]
                                .into(),
                            },
                        ]
                        .into(),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            structural_eq: false,
                            boundary_kind: EnumBoundaryKind::None,
                        },
                    },
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_opt_ref_usize),
            },
            TypeDescriptor {
                id: t_ovf_tuple,
                name: None,
                kind: TypeKind::Tuple(vec![t_usize, t_bool]),
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts::plain(t_ovf_tuple),
            },
            TypeDescriptor {
                id: t_slice_u8,
                name: None,
                kind: TypeKind::Slice(t_u8),
                layout: LayoutFacts::unsized_layout(0, align1),
                js: JsFacts::plain(t_slice_u8),
            },
            TypeDescriptor {
                id: t_ref_slice_u8,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_u8,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts::plain(t_ref_slice_u8),
            },
            TypeDescriptor {
                id: t_ref_u8,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_u8,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ref_u8),
            },
            TypeDescriptor {
                id: t_slice_u16,
                name: None,
                kind: TypeKind::Slice(t_u16),
                layout: LayoutFacts::unsized_layout(0, align2),
                js: JsFacts::plain(t_slice_u16),
            },
            TypeDescriptor {
                id: t_ref_slice_u16,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_u16,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts::plain(t_ref_slice_u16),
            },
            TypeDescriptor {
                id: t_ref_u16,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_u16,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ref_u16),
            },
            TypeDescriptor {
                id: t_slice_i64,
                name: None,
                kind: TypeKind::Slice(t_i64),
                layout: LayoutFacts::unsized_layout(0, align8),
                js: JsFacts::plain(t_slice_i64),
            },
            TypeDescriptor {
                id: t_ref_slice_i64,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_slice_i64,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts::plain(t_ref_slice_i64),
            },
            TypeDescriptor {
                id: t_ref_i64,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_i64,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ref_i64),
            },
            TypeDescriptor {
                id: t_arr_u8_4,
                name: None,
                kind: TypeKind::Array {
                    element: t_u8,
                    length: 4,
                },
                layout: LayoutFacts::sized(4, align1),
                js: JsFacts::plain(t_arr_u8_4),
            },
            TypeDescriptor {
                id: t_ref_arr_u8_4,
                name: None,
                kind: TypeKind::Reference {
                    pointee: t_arr_u8_4,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ref_arr_u8_4),
            },
            TypeDescriptor {
                id: t_ptr_u8,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_u8,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_ptr_u8),
            },
        ] {
            interns.types.insert(d);
        }
        let interns = Arc::new(interns);
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 700,
            },
            instantiation: 0,
        };
        let fname = JsName::new("run_once_fft".to_owned());
        let table = BTreeMap::from([
            (fname.clone(), mk_item(fname.as_str(), Arc::clone(&interns))),
            (
                JsName::new("slice_into_iter".to_owned()),
                mk_item_with_semantic(
                    "slice_into_iter",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
            (
                JsName::new("complex_norm".to_owned()),
                mk_item_with_semantic(
                    "complex_norm",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
            (
                JsName::new("fnv1a_i32".to_owned()),
                mk_item_with_semantic(
                    "fnv1a_i32",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
            (
                JsName::new("black_box_sizes".to_owned()),
                mk_item_with_semantic(
                    "black_box_sizes",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
        ]);
        let eq = |f: &Func| {
            compute_non_react_equiv_hash_with_table(
                &fname,
                &table[&fname],
                f,
                &interns,
                test_hash(b"t"),
                Some(&table),
            )
        };
        let eq_dso = |f: &Func| {
            let funcs: BTreeMap<JsName, Result<Func, Decline>> =
                BTreeMap::from([(fname.clone(), Ok(f.clone()))]);
            let d = StageFnDigests::compute(&table, &funcs, None);
            d.equiv_for_fn_dso(&fname, &table, &funcs).expect("dso eq")
        };

        // 1. Positive Pre-O + Post-O `run_once` shape: static `&FFT_SIZES`, `n - F2` overflow
        //    assert, immutable `&[F1, n - F1, F2, n - F2]`, both Pre-O (`into_iter` + `VecIndex`)
        //    and Post-O (inlined `Iter` with `Switch(cur == end)`, `Option<&usize>` `Discriminant`,
        //    `bin = Deref(ref_bin)`, `Assert(BoundsCheck)`, `BorrowView(Slice(Complex<f64>), Index)`,
        //    `BinaryOp::Offset(*const Complex<f64>, bin)`, `Complex::norm`, `roundf64`,
        //    `FloatToInt`, and inlined `Cast(i32 -> u8)` on `mag_q`!).
        let build_run_once_post_o = |f2_lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_usize, t_ref_slice_complex],
                    result: t_usize,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let n = b.param(t_usize, OriginId(0));
            let harm_slice = b.param(t_ref_slice_complex, OriginId(0));
            let harm_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: harm_slice,
                    from: t_ref_slice_complex,
                    to: t_ptr_complex,
                },
                t_ptr_complex,
                OriginId(0),
            );
            // Unrelated promoted static `&FFT_SIZES` passed to `black_box`.
            let st_sizes = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(mires_object::jir::semantic::StaticRef {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 88,
                        },
                        link_name: s_fft_sizes,
                    }),
                    offset: 0,
                }),
                t_ref_arr_usize4,
                OriginId(0),
            );
            let _bb_sizes = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_black_box,
                    },
                    args: vec![st_sizes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_ref_arr_usize4,
                OriginId(0),
            );
            let f1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 3,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let f2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: f2_lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let sub = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l: n,
                    r: f2,
                    ty: t_ovf_tuple,
                },
                t_ovf_tuple,
                OriginId(0),
            );
            let n_minus_f2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: sub,
                    variant: None,
                    field: 0,
                },
                t_usize,
                OriginId(0),
            );
            let ovf = b.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: sub,
                    variant: None,
                    field: 1,
                },
                t_bool,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Assert {
                    cond: ovf,
                    expected: false,
                    msg: AssertMessage::Overflow {
                        op: BinaryOp::Sub,
                        left: n,
                        right: f2,
                    },
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_arr_usize4,
                    variant: 0,
                    active_field: None,
                    fields: vec![f1, f1, f2, n_minus_f2],
                },
                t_arr_usize4,
                OriginId(0),
            );
            let c_arr = b.cell(t_arr_usize4, false, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell: c_arr,
                    v: arr,
                },
                OriginId(0),
            );
            let p0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(c_arr),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_arr_usize4,
                OriginId(0),
            );
            // Pre-O style ordinary call taking `&[usize; 4]` / `&[usize]`.
            let p1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: p0,
                    from: t_ref_arr_usize4,
                    to: t_ref_slice_usize,
                },
                t_ref_slice_usize,
                OriginId(0),
            );
            let iter_call = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_into_iter,
                    },
                    args: vec![p1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_ptr_usize,
                OriginId(0),
            );
            // Pre-O style `let mut iter = into_iter(&arr); Iterator::next(&mut iter)`:
            // `c_iter` is mutably borrowed, which must NOT bleed `ptr_sens` through
            // `into_iter(&[usize])` back into immutable `c_arr`!
            let c_iter = b.cell(t_ptr_usize, false, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell: c_iter,
                    v: iter_call,
                },
                OriginId(0),
            );
            let _iter_mut = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(c_iter),
                    path: Vec::new(),
                    mutable: true,
                },
                t_ptr_usize_mut,
                OriginId(0),
            );
            // Post-O inlined `slice::Iter<usize>` loop.
            let p2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p1,
                    from: t_ref_slice_usize,
                    to: t_ptr_usize,
                },
                t_ptr_usize,
                OriginId(0),
            );
            let four = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let end_ptr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: p2,
                    r: four,
                    ty: t_ptr_usize,
                },
                t_ptr_usize,
                OriginId(0),
            );
            let bb_loop = b.block();
            let cur_ptr = b.block_param(bb_loop, t_ptr_usize, OriginId(0));
            let bb_body = b.block();
            let bb_unwrapped = b.block();
            let bb_exit = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget::new(bb_loop, vec![p2])),
            );
            let done = b.op(
                bb_loop,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: cur_ptr,
                    r: end_ptr,
                    ty: t_bool,
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(
                bb_loop,
                RTerm::Switch {
                    scrut: done,
                    scrut_ty: t_bool,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 1,
                        target: BlockTarget::new(bb_exit, Vec::new()),
                    }],
                    default: BlockTarget::new(bb_body, Vec::new()),
                },
            );
            let elem_ref_usize = b.op(
                bb_body,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: cur_ptr,
                    from: t_ptr_usize,
                    to: t_ref_usize,
                },
                t_ref_usize,
                OriginId(0),
            );
            let opt = b.op(
                bb_body,
                OpKind::Aggregate {
                    ty: t_opt_ref_usize,
                    variant: 1,
                    active_field: None,
                    fields: vec![elem_ref_usize],
                },
                t_opt_ref_usize,
                OriginId(0),
            );
            let discr = b.op(bb_body, OpKind::Discriminant(opt), t_u8, OriginId(0));
            b.terminate(
                bb_body,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: t_u8,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 1,
                        target: BlockTarget::new(bb_unwrapped, Vec::new()),
                    }],
                    default: BlockTarget::new(bb_exit, Vec::new()),
                },
            );
            let unwrapped_ref = b.op(
                bb_unwrapped,
                OpKind::Field {
                    base: opt,
                    variant: Some(1),
                    field: 0,
                },
                t_ref_usize,
                OriginId(0),
            );
            let bin = b.op(
                bb_unwrapped,
                OpKind::Deref(unwrapped_ref),
                t_usize,
                OriginId(0),
            );
            let in_bounds = b.op(
                bb_unwrapped,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: bin,
                    r: n,
                    ty: t_bool,
                },
                t_bool,
                OriginId(0),
            );
            b.effect(
                bb_unwrapped,
                OpKind::Assert {
                    cond: in_bounds,
                    expected: true,
                    msg: AssertMessage::BoundsCheck {
                        length: n,
                        index: bin,
                    },
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            // Both `BorrowView(Slice(Complex<f64>), [Deref, Index(bin)])`, `VecIndex`, and
            // `BinaryOp::Offset(*const Complex<f64>, bin)`.
            let elem_ref = b.op(
                bb_unwrapped,
                OpKind::BorrowView {
                    root: Root::Value(harm_slice),
                    path: vec![Proj::Deref, Proj::Index(bin)],
                    mutable: false,
                },
                t_ref_complex,
                OriginId(0),
            );
            let _elem_vec = b.op(
                bb_unwrapped,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_vec_idx,
                    },
                    args: vec![harm_slice, bin],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecIndex),
                },
                t_ref_complex,
                OriginId(0),
            );
            let _elem_off = b.op(
                bb_unwrapped,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: harm_ptr,
                    r: bin,
                    ty: t_ptr_complex,
                },
                t_ptr_complex,
                OriginId(0),
            );
            let mag = b.op(
                bb_unwrapped,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_norm,
                    },
                    args: vec![elem_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_f64,
                OriginId(0),
            );
            let rounded = b.op(
                bb_unwrapped,
                OpKind::Intrinsic {
                    name: s_round,
                    types: Vec::new(),
                    fallback: None,
                    args: vec![mag],
                    track_caller: CallerLocation::None,
                },
                t_f64,
                OriginId(0),
            );
            let mag_q = b.op(
                bb_unwrapped,
                OpKind::Cast {
                    kind: CastKind::FloatToInt,
                    v: rounded,
                    from: t_f64,
                    to: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            // Even when `fnv1a_i32` narrows `mag_q as u8`, sensitivity must NOT bleed into `bin`!
            let _narrow_byte = b.op(
                bb_unwrapped,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: mag_q,
                    from: t_usize,
                    to: t_u8,
                },
                t_u8,
                OriginId(0),
            );
            let _h = b.op(
                bb_unwrapped,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_fnv,
                    },
                    args: vec![n, mag_q],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_usize,
                OriginId(0),
            );
            let one = b.op(
                bb_unwrapped,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let next_ptr = b.op(
                bb_unwrapped,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: cur_ptr,
                    r: one,
                    ty: t_ptr_usize,
                },
                t_ptr_usize,
                OriginId(0),
            );
            b.terminate(
                bb_unwrapped,
                RTerm::Goto(BlockTarget::new(bb_loop, vec![next_ptr])),
            );
            b.terminate(bb_exit, RTerm::Return(Some(n)));
            b.finish()
        };
        let f17 = build_run_once_post_o(17);
        let f19 = build_run_once_post_o(19);
        assert_eq!(
            eq(&f17),
            eq(&f19),
            "bench_rustfft run_once F2=17 vs F2=19 must produce identical non-React equiv hash"
        );
        assert_eq!(
            eq_dso(&f17),
            eq_dso(&f19),
            "bench_rustfft run_once F2=17 vs F2=19 with unrelated FFT_SIZES static must match DSO equiv"
        );

        // 2. Negative: `Deref(cur_ptr)` flowing to `Switch` MUST fail closed!
        let build_deref_to_switch = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_usize],
                    result: t_usize,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_usize, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_arr_usize4,
                    variant: 0,
                    active_field: None,
                    fields: vec![c, c, c, c],
                },
                t_arr_usize4,
                OriginId(0),
            );
            let cell = b.cell(t_arr_usize4, false, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: arr },
                OriginId(0),
            );
            let p0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_arr_usize4,
                OriginId(0),
            );
            let p1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p0,
                    from: t_ref_arr_usize4,
                    to: t_ptr_usize,
                },
                t_ptr_usize,
                OriginId(0),
            );
            let loaded = b.op(FuncBuilder::ENTRY, OpKind::Deref(p1), t_usize, OriginId(0));
            let b1 = b.block();
            let b2 = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: loaded,
                    scrut_ty: t_usize,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 17,
                        target: BlockTarget::new(b1, Vec::new()),
                    }],
                    default: BlockTarget::new(b2, Vec::new()),
                },
            );
            b.terminate(b1, RTerm::Return(Some(p)));
            b.terminate(b2, RTerm::Return(Some(p)));
            b.finish()
        };
        assert_ne!(
            eq(&build_deref_to_switch(17)),
            eq(&build_deref_to_switch(19)),
            "Deref(imm_borrow) flowing to Switch MUST fail closed"
        );

        // 3. Negative: `Deref(cur_ptr)` flowing to `BitAnd` with `<= 63` MUST fail closed!
        let build_deref_to_bitand = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_usize],
                    result: t_usize,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_usize, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_arr_usize4,
                    variant: 0,
                    active_field: None,
                    fields: vec![c, c, c, c],
                },
                t_arr_usize4,
                OriginId(0),
            );
            let cell = b.cell(t_arr_usize4, false, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: arr },
                OriginId(0),
            );
            let p0 = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_arr_usize4,
                OriginId(0),
            );
            let p1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: p0,
                    from: t_ref_arr_usize4,
                    to: t_ptr_usize,
                },
                t_ptr_usize,
                OriginId(0),
            );
            let loaded = b.op(FuncBuilder::ENTRY, OpKind::Deref(p1), t_usize, OriginId(0));
            let masked = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: p,
                    r: loaded,
                    ty: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(masked)));
            b.finish()
        };
        assert_ne!(
            eq(&build_deref_to_bitand(31)),
            eq(&build_deref_to_bitand(63)),
            "Deref(imm_borrow) flowing to BitAnd(<=63) MUST fail closed"
        );

        // 4. Negative: mutable `&mut c_arr` MUST fail closed; byte `&[u8; 4]` call arg MUST fail
        //    closed; `Slice(u8)`/`Slice(u16)`/`Slice(i64)` `Proj::Index`, `VecIndex(&[u8])`,
        //    `BinaryOp::Offset(*const u8)` MUST ALL fail closed!
        let build_mut_borrow = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_arr_usize4,
                    variant: 0,
                    active_field: None,
                    fields: vec![c, c, c, c],
                },
                t_arr_usize4,
                OriginId(0),
            );
            let cell = b.cell(t_arr_usize4, false, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: arr },
                OriginId(0),
            );
            let _mb = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_arr_usize4,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(eq(&build_mut_borrow(17)), eq(&build_mut_borrow(19)));

        let build_u8_ref_call = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W8,
                }),
                t_u8,
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_arr_u8_4,
                    variant: 0,
                    active_field: None,
                    fields: vec![c, c, c, c],
                },
                t_arr_u8_4,
                OriginId(0),
            );
            let cell = b.cell(t_arr_u8_4, false, OriginId(0));
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore { cell, v: arr },
                OriginId(0),
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_arr_u8_4,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_into_iter,
                    },
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(eq(&build_u8_ref_call(17)), eq(&build_u8_ref_call(19)));

        for (slice_ref_ty, elem_ref_ty, label) in [
            (t_ref_slice_u8, t_ref_u8, "Slice(u8)"),
            (t_ref_slice_u16, t_ref_u16, "Slice(u16)"),
            (t_ref_slice_i64, t_ref_i64, "Slice(i64)"),
        ] {
            let build_sens_slice_idx = |lit: u128| {
                let mut b = FuncBuilder::new(
                    item_id,
                    Signature {
                        arguments: vec![slice_ref_ty],
                        result: elem_ref_ty,
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                    },
                );
                let s = b.param(slice_ref_ty, OriginId(0));
                let idx = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: lit,
                        width: IntWidth::W32,
                    }),
                    t_usize,
                    OriginId(0),
                );
                let r = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path: vec![Proj::Deref, Proj::Index(idx)],
                        mutable: false,
                    },
                    elem_ref_ty,
                    OriginId(0),
                );
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
                b.finish()
            };
            assert_ne!(
                eq(&build_sens_slice_idx(17)),
                eq(&build_sens_slice_idx(19)),
                "{label} Proj::Index MUST fail closed"
            );
        }

        let build_vec_idx_u8 = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ref_slice_u8],
                    result: t_ref_u8,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let s = b.param(t_ref_slice_u8, OriginId(0));
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_vec_idx_u8,
                    },
                    args: vec![s, idx],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecIndex),
                },
                t_ref_u8,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        assert_ne!(eq(&build_vec_idx_u8(17)), eq(&build_vec_idx_u8(19)));

        let build_u8_offset = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ptr_u8],
                    result: t_ptr_u8,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_ptr_u8, OriginId(0));
            let idx = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: p,
                    r: idx,
                    ty: t_ptr_u8,
                },
                t_ptr_u8,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        assert_ne!(eq(&build_u8_offset(17)), eq(&build_u8_offset(19)));

        // 5. Negative DSO: `StoreThrough(static_ptr, 17 vs 19)` AND thin-ptr scalar reader callee
        //    MUST fail closed!
        let build_static_store = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            );
            let st = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(mires_object::jir::semantic::StaticRef {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 89,
                        },
                        link_name: s_fft_sizes,
                    }),
                    offset: 0,
                }),
                t_ptr_usize_mut,
                OriginId(0),
            );
            let v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough { ptr: st, v },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(
            eq_dso(&build_static_store(17)),
            eq_dso(&build_static_store(19)),
            "StoreThrough into static pointer MUST fail closed in DSO equiv"
        );

        let build_thin_ptr_reader = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ref_usize],
                    result: t_usize,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let ptr = b.param(t_ref_usize, OriginId(0));
            let val = b.op(FuncBuilder::ENTRY, OpKind::Deref(ptr), t_usize, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let sum = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: val,
                    r: c,
                    ty: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
            b.finish()
        };
        assert_ne!(
            eq_dso(&build_thin_ptr_reader(17)),
            eq_dso(&build_thin_ptr_reader(19)),
            "thin-ptr scalar reader callee MUST fail closed in DSO equiv"
        );
    }

    #[test]
    fn stage_fn_digests_react_memo_marker_tracks_markers_and_skips_non_react() {
        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_box_new = interns.intern_str("mires.host.boxnew");
        let s_no_memo = interns.intern_str("mires.host.nomemo");
        let s_react_hook = interns.intern_str("react_use_state");
        let b_react_hook =
            interns.intern_bytes(br#"{"op":"call","module":"react","name":"useState"}"#);
        let b_console = interns.intern_bytes(br#"{"op":"call","global":"console","name":"log"}"#);
        let s_dispatch = interns.intern_str(REACT_ISLAND_DISPATCH_MARKER_PROP);
        let interns = Arc::new(interns);
        let mk_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: h,
            },
            instantiation: 0,
        };

        let n_plain = JsName::new("plain_math".to_owned());
        let n_console = JsName::new("console_log".to_owned());
        let n_box = JsName::new("react_box".to_owned());
        let n_hook = JsName::new("react_hook".to_owned());
        let n_nomemo = JsName::new("react_nomemo".to_owned());
        let n_island = JsName::new("react_island".to_owned());

        let f_plain = {
            let mut b = FuncBuilder::new(
                mk_id(1),
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
            b.finish()
        };
        let f_console = {
            let mut b = FuncBuilder::new(
                mk_id(2),
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(20),
                        link_name: s_react_hook,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_console)),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        let f_box = {
            let mut b = FuncBuilder::new(
                mk_id(3),
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(21),
                        link_name: s_box_new,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_box_new,
                        def: DefinitionId {
                            crate_id: 3,
                            local_hash: 21,
                        },
                        helpers: Vec::new(),
                    }),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        let f_hook = {
            let mut b = FuncBuilder::new(
                mk_id(4),
                Signature {
                    arguments: vec![t_u32],
                    result: t_u32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(22),
                        link_name: s_react_hook,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_react_hook)),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        let f_nomemo = {
            let mut b = FuncBuilder::new(
                mk_id(5),
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        section: s_no_memo,
                        def: DefinitionId {
                            crate_id: 3,
                            local_hash: 23,
                        },
                        helpers: Vec::new(),
                    },
                    args: Vec::new(),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        let f_island = {
            let mut b = FuncBuilder::new(
                mk_id(6),
                Signature {
                    arguments: vec![t_u32, t_u32, t_u32],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let _p0 = b.param(t_u32, OriginId(0));
            let _p1 = b.param(t_u32, OriginId(0));
            let _p2 = b.param(t_u32, OriginId(0));
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(s_dispatch)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };

        let table: BTreeMap<JsName, LinkItem> =
            [&n_plain, &n_console, &n_box, &n_hook, &n_nomemo, &n_island]
                .into_iter()
                .map(|n| (n.clone(), mk_item(n.as_str(), Arc::clone(&interns))))
                .collect();
        let funcs: BTreeMap<JsName, Result<Func, Decline>> = [
            (n_plain.clone(), Ok(f_plain)),
            (n_console.clone(), Ok(f_console)),
            (n_box.clone(), Ok(f_box)),
            (n_hook.clone(), Ok(f_hook)),
            (n_nomemo.clone(), Ok(f_nomemo)),
            (n_island.clone(), Ok(f_island)),
        ]
        .into_iter()
        .collect();

        let d = StageFnDigests::compute(&table, &funcs, None);
        assert!(
            !d.has_any_react_memo_marker(&BTreeSet::from([n_plain.clone(), n_console])),
            "non-React plain/console functions must report zero React markers"
        );
        for marker_fn in [&n_box, &n_hook, &n_nomemo, &n_island] {
            assert!(
                d.has_any_react_memo_marker(&BTreeSet::from([n_plain.clone(), marker_fn.clone()])),
                "React marker function `{}` MUST trigger has_any_react_memo_marker",
                marker_fn.as_str()
            );
        }
    }

    #[test]
    fn array_identity_snapshot_hits_across_equiv_edit_and_fails_closed_on_env_change() {
        let cache = PostOB1MemCache::new();
        let env1 = Hash128::of(b"arr_id_env1");
        let env2 = Hash128::of(b"arr_id_env2_pod_flat_changed");
        let f_name = JsName::new("fft_kernel".to_owned());
        let exact1 = BTreeMap::from([(f_name.clone(), Hash128::of(b"exact_f2_31"))]);
        let exact2 = BTreeMap::from([(f_name.clone(), Hash128::of(b"exact_f2_37"))]);
        let equiv1 = BTreeMap::from([(f_name.clone(), Hash128::of(b"equiv_same"))]);
        let val = Arc::new(CachedArrayIdentityResult {
            id_free: BTreeMap::from([(f_name.clone(), 0b101)]),
            windowed: BTreeMap::from([(f_name, 0b10)]),
        });

        cache.insert_array_identity(
            env1,
            Arc::new(exact1.clone()),
            Arc::new(equiv1),
            Arc::clone(&val),
        );

        // 1. Exact hit returns cached id_free and windowed masks.
        let hit_exact = cache
            .probe_array_identity(env1, &exact1, |_| None)
            .expect("exact hit must succeed");
        assert_eq!(hit_exact.id_free, val.id_free);
        assert_eq!(hit_exact.windowed, val.windowed);

        // 2. Changed exact hash with matching equiv hash hits.
        let hit_equiv = cache
            .probe_array_identity(env1, &exact2, |_| Some(Hash128::of(b"equiv_same")))
            .expect("equiv hit must succeed");
        assert_eq!(hit_equiv.id_free, val.id_free);
        assert_eq!(hit_equiv.windowed, val.windowed);

        // 3. Changed equiv hash fails closed.
        assert!(
            cache
                .probe_array_identity(env1, &exact2, |_| Some(Hash128::of(b"equiv_diff")))
                .is_none(),
            "mismatched equiv hash must fail closed"
        );

        // 4. Changed env digest (e.g. pod_flat / repr_keys / universes) fails closed.
        assert!(
            cache
                .probe_array_identity(env2, &exact1, |_| None)
                .is_none(),
            "changed env digest must fail closed"
        );

        // 5. `clear()` purges `array_identity`.
        cache.clear();
        assert!(cache
            .probe_array_identity(env1, &exact1, |_| None)
            .is_none());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies exact bench_rustfft Value-rooted BorrowView + RawView + NonNull Transmute chain and negative fail-closed guards"
    )]
    fn non_react_equiv_real_rustfft_raw_view_and_nonnull_transmute_chain_and_negative_guards() {
        let mut interns = Interns::new();
        let align1 = std::num::NonZeroU64::new(1).expect("non-zero");
        let align4 = std::num::NonZeroU64::new(4).expect("non-zero");
        let align8 = std::num::NonZeroU64::new(8).expect("non-zero");
        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_u8 = TypeId(3);
        let t_usize = TypeId(4);
        let t_u64 = TypeId(5);
        let t_f64 = TypeId(6);
        let t_complex = TypeId(7);
        let t_slice_complex = TypeId(8);
        let t_ref_slice_complex = TypeId(9);
        let t_ref_complex = TypeId(10);
        let t_arr_usize4 = TypeId(11);
        let t_ref_arr_usize4 = TypeId(12);
        let t_mut_arr_usize4 = TypeId(13);
        let t_slice_usize = TypeId(14);
        let t_ref_slice_usize = TypeId(15);
        let t_ptr_slice_usize = TypeId(16);
        let t_mut_ptr_slice_usize = TypeId(17);
        let t_nonnull_slice_usize = TypeId(18);
        let t_ptr_usize = TypeId(19);
        let t_mut_ptr_usize = TypeId(20);
        let t_pat_ptr_usize = TypeId(21);
        let t_nonnull_usize = TypeId(22);
        let t_ref_usize = TypeId(23);
        let t_mut_ref_usize = TypeId(24);
        let t_slice_u8 = TypeId(25);
        let t_ref_slice_u8 = TypeId(26);
        let t_ptr_slice_u8 = TypeId(27);
        let t_ptr_u8 = TypeId(28);
        let t_nonnull_u8 = TypeId(29);
        let t_arr_u8_4 = TypeId(30);
        let t_ptr_arr_u8_4 = TypeId(31);

        let s_complex = interns.intern_str("Complex");
        let s_re = interns.intern_str("re");
        let s_im = interns.intern_str("im");
        let s_nonnull = interns.intern_str("NonNull");
        let s_ptr_field = interns.intern_str("pointer");
        let s_fft_sizes = interns.intern_str("FFT_SIZES");
        let s_black_box = interns.intern_str("black_box_sizes");

        let mk_plain_ptr = |id: TypeId, kind: TypeKind, size: u64, peeled: TypeId| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, align4),
            js: JsFacts {
                peeled,
                ..JsFacts::plain(id)
            },
        };

        for d in [
            TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(t_unit),
            },
            TypeDescriptor {
                id: t_bool,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, align1),
                js: JsFacts::plain(t_bool),
            },
            TypeDescriptor {
                id: t_u8,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                layout: LayoutFacts::sized(1, align1),
                js: JsFacts::plain(t_u8),
            },
            TypeDescriptor {
                id: t_usize,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_usize),
            },
            TypeDescriptor {
                id: t_u64,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W64,
                },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts::plain(t_u64),
            },
            TypeDescriptor {
                id: t_f64,
                name: None,
                kind: TypeKind::Float(FloatWidth::F64),
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts::plain(t_f64),
            },
            TypeDescriptor {
                id: t_complex,
                name: Some(s_complex),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 801,
                    },
                    args: vec![t_f64],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_complex,
                        fields: vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_re),
                                ty: t_f64,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_im),
                                ty: t_f64,
                                offset: 8,
                            },
                        ]
                        .into(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, align8),
                js: JsFacts::plain(t_complex),
            },
            TypeDescriptor {
                id: t_slice_complex,
                name: None,
                kind: TypeKind::Slice(t_complex),
                layout: LayoutFacts::unsized_layout(0, align8),
                js: JsFacts::plain(t_slice_complex),
            },
            mk_plain_ptr(
                t_ref_slice_complex,
                TypeKind::Reference {
                    pointee: t_slice_complex,
                    mutable: false,
                },
                8,
                t_ref_slice_complex,
            ),
            mk_plain_ptr(
                t_ref_complex,
                TypeKind::Reference {
                    pointee: t_complex,
                    mutable: false,
                },
                4,
                t_ref_complex,
            ),
            TypeDescriptor {
                id: t_arr_usize4,
                name: None,
                kind: TypeKind::Array {
                    element: t_usize,
                    length: 4,
                },
                layout: LayoutFacts::sized(16, align4),
                js: JsFacts::plain(t_arr_usize4),
            },
            mk_plain_ptr(
                t_ref_arr_usize4,
                TypeKind::Reference {
                    pointee: t_arr_usize4,
                    mutable: false,
                },
                4,
                t_ref_arr_usize4,
            ),
            mk_plain_ptr(
                t_mut_arr_usize4,
                TypeKind::Reference {
                    pointee: t_arr_usize4,
                    mutable: true,
                },
                4,
                t_mut_arr_usize4,
            ),
            TypeDescriptor {
                id: t_slice_usize,
                name: None,
                kind: TypeKind::Slice(t_usize),
                layout: LayoutFacts::unsized_layout(0, align4),
                js: JsFacts::plain(t_slice_usize),
            },
            mk_plain_ptr(
                t_ref_slice_usize,
                TypeKind::Reference {
                    pointee: t_slice_usize,
                    mutable: false,
                },
                8,
                t_ref_slice_usize,
            ),
            mk_plain_ptr(
                t_ptr_slice_usize,
                TypeKind::RawPointer {
                    pointee: t_slice_usize,
                    mutable: false,
                },
                8,
                t_ptr_slice_usize,
            ),
            mk_plain_ptr(
                t_mut_ptr_slice_usize,
                TypeKind::RawPointer {
                    pointee: t_slice_usize,
                    mutable: true,
                },
                8,
                t_mut_ptr_slice_usize,
            ),
            TypeDescriptor {
                id: t_nonnull_slice_usize,
                name: Some(s_nonnull),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 802,
                    },
                    args: vec![t_slice_usize],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_nonnull,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr_field),
                            ty: t_ptr_slice_usize,
                            offset: 0,
                        }]
                        .into(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, align4),
                js: JsFacts {
                    peeled: t_ptr_slice_usize,
                    ..JsFacts::plain(t_nonnull_slice_usize)
                },
            },
            mk_plain_ptr(
                t_ptr_usize,
                TypeKind::RawPointer {
                    pointee: t_usize,
                    mutable: false,
                },
                4,
                t_ptr_usize,
            ),
            mk_plain_ptr(
                t_mut_ptr_usize,
                TypeKind::RawPointer {
                    pointee: t_usize,
                    mutable: true,
                },
                4,
                t_mut_ptr_usize,
            ),
            TypeDescriptor {
                id: t_pat_ptr_usize,
                name: None,
                kind: TypeKind::Pattern(t_ptr_usize),
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_pat_ptr_usize),
            },
            TypeDescriptor {
                id: t_nonnull_usize,
                name: Some(s_nonnull),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 803,
                    },
                    args: vec![t_usize],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_nonnull,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr_field),
                            ty: t_pat_ptr_usize,
                            offset: 0,
                        }]
                        .into(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    peeled: t_pat_ptr_usize,
                    ..JsFacts::plain(t_nonnull_usize)
                },
            },
            mk_plain_ptr(
                t_ref_usize,
                TypeKind::Reference {
                    pointee: t_usize,
                    mutable: false,
                },
                4,
                t_ref_usize,
            ),
            mk_plain_ptr(
                t_mut_ref_usize,
                TypeKind::Reference {
                    pointee: t_usize,
                    mutable: true,
                },
                4,
                t_mut_ref_usize,
            ),
            TypeDescriptor {
                id: t_slice_u8,
                name: None,
                kind: TypeKind::Slice(t_u8),
                layout: LayoutFacts::unsized_layout(0, align1),
                js: JsFacts::plain(t_slice_u8),
            },
            mk_plain_ptr(
                t_ref_slice_u8,
                TypeKind::Reference {
                    pointee: t_slice_u8,
                    mutable: false,
                },
                8,
                t_ref_slice_u8,
            ),
            mk_plain_ptr(
                t_ptr_slice_u8,
                TypeKind::RawPointer {
                    pointee: t_slice_u8,
                    mutable: false,
                },
                8,
                t_ptr_slice_u8,
            ),
            mk_plain_ptr(
                t_ptr_u8,
                TypeKind::RawPointer {
                    pointee: t_u8,
                    mutable: false,
                },
                4,
                t_ptr_u8,
            ),
            TypeDescriptor {
                id: t_nonnull_u8,
                name: Some(s_nonnull),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: 804,
                    },
                    args: vec![t_u8],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_nonnull,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Name(s_ptr_field),
                            ty: t_ptr_u8,
                            offset: 0,
                        }]
                        .into(),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    peeled: t_ptr_u8,
                    ..JsFacts::plain(t_nonnull_u8)
                },
            },
            TypeDescriptor {
                id: t_arr_u8_4,
                name: None,
                kind: TypeKind::Array {
                    element: t_u8,
                    length: 4,
                },
                layout: LayoutFacts::sized(4, align1),
                js: JsFacts::plain(t_arr_u8_4),
            },
            mk_plain_ptr(
                t_ptr_arr_u8_4,
                TypeKind::RawPointer {
                    pointee: t_arr_u8_4,
                    mutable: false,
                },
                4,
                t_ptr_arr_u8_4,
            ),
        ] {
            interns.types.insert(d);
        }
        let interns = Arc::new(interns);
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 850,
            },
            instantiation: 0,
        };
        let fname = JsName::new("run_once_real_shape".to_owned());
        let table = BTreeMap::from([
            (fname.clone(), mk_item(fname.as_str(), Arc::clone(&interns))),
            (
                JsName::new("black_box_sizes".to_owned()),
                mk_item_with_semantic(
                    "black_box_sizes",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
        ]);
        let eq = |f: &Func| {
            compute_non_react_equiv_hash_with_table(
                &fname,
                &table[&fname],
                f,
                &interns,
                test_hash(b"t"),
                Some(&table),
            )
        };
        let eq_dso = |f: &Func| {
            let funcs: BTreeMap<JsName, Result<Func, Decline>> =
                BTreeMap::from([(fname.clone(), Ok(f.clone()))]);
            let d = StageFnDigests::compute(&table, &funcs, None);
            d.equiv_for_fn_dso(&fname, &table, &funcs).expect("dso eq")
        };

        // 1. Exact real `bench_rustfft` Post-O SSA chain:
        //    `Aggregate([usize; 4])` -> `BorrowView(Value, [], false)` -> `PointerCoercion` ->
        //    `RawView(Value, [Deref], false)` -> `Transmute(*const [usize] -> NonNull<[usize]>)`
        //    -> `Transmute(NonNull<[usize]> -> *mut [usize])` -> `PtrToPtr(*mut [usize] -> *mut usize)`
        //    -> `Transmute(*mut usize -> NonNull<usize>)` -> loop phi -> `Transmute` -> `Offset`
        //    -> `Transmute` -> `Transmute(NonNull<usize> -> &usize)` -> `Deref` -> `BoundsCheck`
        //    -> `BorrowView(Slice(Complex<f64>), [Deref, Index])`.
        let build_real_chain = |f2_lit: u128, deref_to_switch: bool, write_through_mut: bool| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_usize, t_ref_slice_complex],
                    result: t_usize,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let n = b.param(t_usize, OriginId(0));
            let harm = b.param(t_ref_slice_complex, OriginId(0));
            let st_sizes = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(mires_object::jir::semantic::StaticRef {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 851,
                        },
                        link_name: s_fft_sizes,
                    }),
                    offset: 0,
                }),
                t_ref_arr_usize4,
                OriginId(0),
            );
            let _bb = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_black_box,
                    },
                    args: vec![st_sizes],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_ref_arr_usize4,
                OriginId(0),
            );
            let f1 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 3,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let f2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: f2_lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let n_sub_f2 = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: n,
                    r: f2,
                    ty: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_arr_usize4,
                    variant: 0,
                    active_field: None,
                    fields: vec![f1, f1, f2, n_sub_f2],
                },
                t_arr_usize4,
                OriginId(0),
            );
            let b_ref = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_arr_usize4,
                OriginId(0),
            );
            let slice_ref = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: b_ref,
                    from: t_ref_arr_usize4,
                    to: t_ref_slice_usize,
                },
                t_ref_slice_usize,
                OriginId(0),
            );
            let raw_slice = b.op(
                FuncBuilder::ENTRY,
                OpKind::RawView {
                    root: Root::Value(slice_ref),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ptr_slice_usize,
                OriginId(0),
            );
            let nn_slice = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw_slice,
                    from: t_ptr_slice_usize,
                    to: t_nonnull_slice_usize,
                },
                t_nonnull_slice_usize,
                OriginId(0),
            );
            let mut_slice = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: nn_slice,
                    from: t_nonnull_slice_usize,
                    to: t_mut_ptr_slice_usize,
                },
                t_mut_ptr_slice_usize,
                OriginId(0),
            );
            let mut_elem = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: mut_slice,
                    from: t_mut_ptr_slice_usize,
                    to: t_mut_ptr_usize,
                },
                t_mut_ptr_usize,
                OriginId(0),
            );
            if write_through_mut {
                b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: mut_elem,
                        v: n,
                    },
                    OriginId(0),
                );
            }
            let nn_elem = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: mut_elem,
                    from: t_mut_ptr_usize,
                    to: t_nonnull_usize,
                },
                t_nonnull_usize,
                OriginId(0),
            );
            let zero = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let four = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let bb_hdr = b.block();
            let p_nn = b.block_param(bb_hdr, t_nonnull_usize, OriginId(0));
            let p_idx = b.block_param(bb_hdr, t_usize, OriginId(0));
            let bb_body = b.block();
            let bb_exit = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Goto(BlockTarget::new(bb_hdr, vec![nn_elem, zero])),
            );
            let done = b.op(
                bb_hdr,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: p_idx,
                    r: four,
                    ty: t_bool,
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(
                bb_hdr,
                RTerm::Switch {
                    scrut: done,
                    scrut_ty: t_bool,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 0,
                        target: BlockTarget::new(bb_body, Vec::new()),
                    }],
                    default: BlockTarget::new(bb_exit, Vec::new()),
                },
            );
            let p_raw = b.op(
                bb_body,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_nn,
                    from: t_nonnull_usize,
                    to: t_mut_ptr_usize,
                },
                t_mut_ptr_usize,
                OriginId(0),
            );
            let p_off = b.op(
                bb_body,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: p_raw,
                    r: p_idx,
                    ty: t_mut_ptr_usize,
                },
                t_mut_ptr_usize,
                OriginId(0),
            );
            let p_nn2 = b.op(
                bb_body,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_off,
                    from: t_mut_ptr_usize,
                    to: t_nonnull_usize,
                },
                t_nonnull_usize,
                OriginId(0),
            );
            let p_ref = b.op(
                bb_body,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_nn2,
                    from: t_nonnull_usize,
                    to: t_ref_usize,
                },
                t_ref_usize,
                OriginId(0),
            );
            let bin = b.op(bb_body, OpKind::Deref(p_ref), t_usize, OriginId(0));
            let in_bounds = b.op(
                bb_body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: bin,
                    r: n,
                    ty: t_bool,
                },
                t_bool,
                OriginId(0),
            );
            b.effect(
                bb_body,
                OpKind::Assert {
                    cond: in_bounds,
                    expected: true,
                    msg: AssertMessage::BoundsCheck {
                        length: n,
                        index: bin,
                    },
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            let _elem = b.op(
                bb_body,
                OpKind::BorrowView {
                    root: Root::Value(harm),
                    path: vec![Proj::Deref, Proj::Index(bin)],
                    mutable: false,
                },
                t_ref_complex,
                OriginId(0),
            );
            let one = b.op(
                bb_body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let next_i = b.op(
                bb_body,
                OpKind::Binary {
                    op: BinaryOp::AddUnchecked,
                    l: p_idx,
                    r: one,
                    ty: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            if deref_to_switch {
                b.terminate(
                    bb_body,
                    RTerm::Switch {
                        scrut: bin,
                        scrut_ty: t_usize,
                        cases: vec![mires_jir_ssa::repr::SwitchCase {
                            value: 31,
                            target: BlockTarget::new(bb_exit, Vec::new()),
                        }],
                        default: BlockTarget::new(bb_hdr, vec![p_nn, next_i]),
                    },
                );
            } else {
                b.terminate(
                    bb_body,
                    RTerm::Goto(BlockTarget::new(bb_hdr, vec![p_nn, next_i])),
                );
            }
            b.terminate(bb_exit, RTerm::Return(Some(n)));
            b.finish()
        };

        let f31 = build_real_chain(31, false, false);
        let f37 = build_real_chain(37, false, false);
        assert_eq!(
            eq(&f31),
            eq(&f37),
            "real bench_rustfft Value-rooted BorrowView + RawView + NonNull Transmute chain must match non-React equiv on F2=31 vs 37"
        );
        assert_eq!(
            eq_dso(&f31),
            eq_dso(&f37),
            "real bench_rustfft chain must match DSO equiv on F2=31 vs 37"
        );

        // 2. Negative: Deref flowing to Switch through Value-rooted BorrowView + RawView + NonNull
        //    Transmute MUST fail closed!
        assert_ne!(
            eq(&build_real_chain(31, true, false)),
            eq(&build_real_chain(37, true, false)),
            "Deref(NonNull<usize>) -> Switch MUST propagate ptr_sens back through Transmute/RawView/BorrowView(Value)"
        );

        // 3. Negative: StoreThrough via `*mut usize` derived from `NonNull::cast` MUST fail closed!
        assert_ne!(
            eq(&build_real_chain(31, false, true)),
            eq(&build_real_chain(37, false, true)),
            "StoreThrough(*mut usize) MUST propagate ptr_sens back into borrowed Value"
        );

        // 4. Negative: mutable `BorrowView(Value, [], true)` MUST fail closed!
        let build_mut_val_borrow = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_arr_usize4,
                    variant: 0,
                    active_field: None,
                    fields: vec![c, c, c, c],
                },
                t_arr_usize4,
                OriginId(0),
            );
            let _mb = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_arr_usize4,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(eq(&build_mut_val_borrow(31)), eq(&build_mut_val_borrow(37)));

        // 5. Negative: `Transmute(f64 -> u64)`, `Transmute(*const usize -> &mut usize)`,
        //    `Transmute(*const usize -> *const [u8; 4])`, `Transmute(*const u8 -> NonNull<u8>)`,
        //    and `RawView(&[u8], [Deref], false)` MUST ALL fail closed!
        assert!(!is_safe_ptr_transmute(&interns, t_f64, t_u64));
        assert!(!is_safe_ptr_transmute(
            &interns,
            t_ptr_usize,
            t_mut_ref_usize
        ));
        assert!(!is_safe_ptr_transmute(
            &interns,
            t_ptr_usize,
            t_ptr_arr_u8_4
        ));
        assert!(!is_safe_ptr_transmute(&interns, t_ptr_u8, t_nonnull_u8));
        assert!(is_safe_ptr_transmute(
            &interns,
            t_ptr_slice_usize,
            t_nonnull_slice_usize
        ));
        assert!(is_safe_ptr_transmute(
            &interns,
            t_mut_ptr_usize,
            t_nonnull_usize
        ));
        assert!(is_safe_ptr_transmute(
            &interns,
            t_nonnull_usize,
            t_ref_usize
        ));

        let build_u8_raw_view = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_unit,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W8,
                }),
                t_u8,
                OriginId(0),
            );
            let arr = b.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: t_arr_u8_4,
                    variant: 0,
                    active_field: None,
                    fields: vec![c, c, c, c],
                },
                t_arr_u8_4,
                OriginId(0),
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: Vec::new(),
                    mutable: false,
                },
                t_ref_slice_u8,
                OriginId(0),
            );
            let _raw = b.op(
                FuncBuilder::ENTRY,
                OpKind::RawView {
                    root: Root::Value(r),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                t_ptr_slice_u8,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(eq(&build_u8_raw_view(31)), eq(&build_u8_raw_view(37)));
    }

    #[test]
    fn dead_static_once_probe_fails_closed_when_post_rewrite_marker_str_id_shifts_or_vanishes() {
        let (mut ins1, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let s_existing = ins1.intern_str("existing_callee");
        let _s_pad = ins1.intern_str("unrelated_cgu_pad");
        let s_undef = ins1.intern_str("mires.host.undefined");
        let ins1 = Arc::new(ins1);

        // Pre-rewrite function only references `s_existing` (never `s_undef`).
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 991,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![],
            result: t_u32,
            abi: AbiSignature::default(),
        };
        let pre_func = {
            let mut b = FuncBuilder::new(item_id, sig.clone());
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_existing,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };
        // Post-rewrite `dead_static_once` mints `HostPayload::Marker { section: s_undef }`
        // without mutating CGU `Interns`.
        let post_vf = {
            let mut b = FuncBuilder::new(item_id, sig);
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_existing,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_undef,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 0,
                        },
                        helpers: Vec::new(),
                    }),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
                .into_verified::<PreAbi>(&ins1.types)
                .expect("post_vf verifies")
        };

        let fname = JsName::new("once_user".to_owned());
        let item1 = mk_item(fname.as_str(), Arc::clone(&ins1));
        let table1 = BTreeMap::from([(fname.clone(), item1.clone())]);
        let funcs1: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(fname.clone(), Ok(pre_func))]);
        let d1 = StageFnDigests::compute(&table1, &funcs1, None);
        let ex1 = d1.exact_of(&fname).expect("exact1");
        let lraw1 = d1.local_raw_of(&fname).expect("lraw1");
        let bind1 =
            compute_func_interns_binding_hash(&fname, post_vf.as_func(), &item1, &ins1, ex1);

        let cache = PostOB1MemCache::new();
        let env = test_hash(b"dso_p0_2_env");
        let eq1 = d1.exact.clone();
        cache.insert_dead_static_once(
            env,
            Arc::clone(&d1.exact),
            eq1,
            CachedDeadStaticOnceResult {
                modified_funcs: BTreeMap::from([(fname.clone(), Arc::new(post_vf))]),
                touched_input_local_raw_hashes: BTreeMap::from([(fname.clone(), lraw1)]),
                touched_output_binding_hashes: BTreeMap::from([(fname.clone(), bind1)]),
            },
        );

        let probe_against = |table: &BTreeMap<JsName, LinkItem>, d: &StageFnDigests| {
            cache.probe_dead_static_once(
                env,
                &d.exact,
                |n| d.local_raw_of(n),
                |n, f| {
                    let it = table.get(n)?;
                    let ins = it.jir.interns()?;
                    let ex = d.exact_of(n)?;
                    Some(compute_func_interns_binding_hash(n, f, it, ins, ex))
                },
                |_| None,
            )
        };

        // Control: identical `Interns` hits.
        assert!(probe_against(&table1, &d1).is_some());

        // Shifted CGU string: insert an unrelated string before `mires.host.undefined` so
        // `s_existing` keeps the same StrId (pre-rewrite `local_raw` stays identical!), while
        // `s_undef` now resolves to `"unrelated_cgu_pad"`.
        let (mut ins2, _, _, _, _) = mk_basic_interns();
        assert_eq!(ins2.intern_str("existing_callee"), s_existing);
        let _ = ins2.intern_str("inserted_before_pad");
        let _ = ins2.intern_str("unrelated_cgu_pad");
        let _ = ins2.intern_str("mires.host.undefined");
        let ins2 = Arc::new(ins2);
        let table2 = BTreeMap::from([(fname.clone(), mk_item(fname.as_str(), Arc::clone(&ins2)))]);
        let d2 = StageFnDigests::compute(&table2, &funcs1, None);
        assert_eq!(
            d2.local_raw_of(&fname),
            Some(lraw1),
            "pre-rewrite local_raw stays identical when only an unreferenced CGU string shifts"
        );
        assert!(
            probe_against(&table2, &d2).is_none(),
            "probe_dead_static_once must fail closed when post-rewrite Marker StrId shifts"
        );

        // Removed CGU string: `s_undef` is now out-of-bounds (dangling StrId!).
        let (mut ins3, _, _, _, _) = mk_basic_interns();
        assert_eq!(ins3.intern_str("existing_callee"), s_existing);
        let ins3 = Arc::new(ins3);
        let table3 = BTreeMap::from([(fname.clone(), mk_item(fname.as_str(), Arc::clone(&ins3)))]);
        let d3 = StageFnDigests::compute(&table3, &funcs1, None);
        assert_eq!(d3.local_raw_of(&fname), Some(lraw1));
        assert!(
            probe_against(&table3, &d3).is_none(),
            "probe_dead_static_once must fail closed when post-rewrite Marker StrId vanishes"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "pins P0-3 copy_nonoverlapping/write_bytes count and raw alloc align/return non-collision"
    )]
    fn non_react_equiv_preserves_scalar_args_for_copy_nonoverlapping_write_bytes_and_raw_alloc() {
        use std::num::NonZeroU64;

        let (mut interns, t_usize, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let align1 = NonZeroU64::new(1).expect("align 1");
        let align4 = NonZeroU64::new(4).expect("align 4");
        let t_unit = TypeId(700);
        let t_u8 = TypeId(701);
        let t_const_u8 = TypeId(702);
        let t_mut_u8 = TypeId(703);
        for d in [
            TypeDescriptor {
                id: t_unit,
                name: None,
                kind: TypeKind::Tuple(Vec::new()),
                layout: LayoutFacts::sized(0, align1),
                js: JsFacts::plain(t_unit),
            },
            TypeDescriptor {
                id: t_u8,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W8,
                },
                layout: LayoutFacts::sized(1, align1),
                js: JsFacts::plain(t_u8),
            },
            TypeDescriptor {
                id: t_const_u8,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_u8,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_const_u8),
            },
            TypeDescriptor {
                id: t_mut_u8,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: t_u8,
                    mutable: true,
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts::plain(t_mut_u8),
            },
        ] {
            interns.types.insert(d);
        }
        let s_copy_fn = interns.intern_str("core_ptr_copy_nonoverlapping");
        let s_write_bytes_fn = interns.intern_str("core_ptr_write_bytes");
        let s_alloc_fn = interns.intern_str("__rust_alloc");
        let s_custom_ptr_fn = interns.intern_str("make_custom_ptr_ordinary");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let caller_item = mk_item("p0_3_caller", Arc::clone(&interns));
        let table = BTreeMap::from([
            (caller_item.name.clone(), caller_item.clone()),
            (
                JsName::new("core_ptr_copy_nonoverlapping".to_owned()),
                mk_item_with_semantic(
                    "core_ptr_copy_nonoverlapping",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
            (
                JsName::new("core_ptr_write_bytes".to_owned()),
                mk_item_with_semantic(
                    "core_ptr_write_bytes",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
            (
                JsName::new("__rust_alloc".to_owned()),
                mk_item_with_semantic(
                    "__rust_alloc",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
            (
                JsName::new("make_custom_ptr_ordinary".to_owned()),
                mk_item_with_semantic(
                    "make_custom_ptr_ordinary",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_usize,
                ),
            ),
        ]);
        let eq = |f: &Func| {
            compute_non_react_equiv_hash_with_table(
                &caller_item.name,
                &caller_item,
                f,
                &interns,
                tt,
                Some(&table),
            )
        };
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 992,
            },
            instantiation: 0,
        };

        // Repro 1a: `copy_nonoverlapping(src, dst, (x & 0xFFFF_FFF0) + 15)` vs `+ 16` returning `()`.
        let build_copy_count = |addend: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_const_u8, t_mut_u8, t_usize],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let src = b.param(t_const_u8, OriginId(0));
            let dst = b.param(t_mut_u8, OriginId(0));
            let x = b.param(t_usize, OriginId(0));
            let mask = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0xFFFF_FFF0,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let masked = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: x,
                    r: mask,
                    ty: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: addend,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let count = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: masked,
                    r: c,
                    ty: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_copy_fn,
                    },
                    args: vec![src, dst, count],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(
            eq(&build_copy_count(15)),
            eq(&build_copy_count(16)),
            "copy_nonoverlapping count (x & 0xFFFF_FFF0) + 15 vs + 16 must NOT collide"
        );

        // Repro 1b: `write_bytes(dst, 0u8, (x & 0xFFFF_FFF0) + 15)` vs `+ 16` returning `()`.
        let build_write_bytes_count = |addend: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_mut_u8, t_usize],
                    result: t_unit,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let dst = b.param(t_mut_u8, OriginId(0));
            let x = b.param(t_usize, OriginId(0));
            let val = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                t_u8,
                OriginId(0),
            );
            let mask = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0xFFFF_FFF0,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let masked = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: x,
                    r: mask,
                    ty: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: addend,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let count = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: masked,
                    r: c,
                    ty: t_usize,
                },
                t_usize,
                OriginId(0),
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_write_bytes_fn,
                    },
                    args: vec![dst, val, count],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };
        assert_ne!(
            eq(&build_write_bytes_count(15)),
            eq(&build_write_bytes_count(16)),
            "write_bytes count (x & 0xFFFF_FFF0) + 15 vs + 16 must NOT collide"
        );

        // Repro 2a & 2b & 2c: `alloc(n, 16)` vs `alloc(n, 32)` (both returning `*mut u8` and `()`,
        // and also via a non-raw-alloc ordinary pointer-returning callee).
        let build_alloc_align = |callee_sym: StrId, align: u128, return_ptr: bool| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_usize],
                    result: if return_ptr { t_mut_u8 } else { t_unit },
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let n = b.param(t_usize, OriginId(0));
            let a = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: align,
                    width: IntWidth::W32,
                }),
                t_usize,
                OriginId(0),
            );
            let p = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: callee_sym,
                    },
                    args: vec![n, a],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_mut_u8,
                OriginId(0),
            );
            b.terminate(
                FuncBuilder::ENTRY,
                if return_ptr {
                    RTerm::Return(Some(p))
                } else {
                    RTerm::Return(None)
                },
            );
            b.finish()
        };
        assert_ne!(
            eq(&build_alloc_align(s_alloc_fn, 16, true)),
            eq(&build_alloc_align(s_alloc_fn, 32, true)),
            "make_buf returning alloc(n, 16) vs alloc(n, 32) must NOT collide"
        );
        assert_ne!(
            eq(&build_alloc_align(s_alloc_fn, 16, false)),
            eq(&build_alloc_align(s_alloc_fn, 32, false)),
            "void caller of alloc(n, 16) vs alloc(n, 32) must NOT collide"
        );
        assert_ne!(
            eq(&build_alloc_align(s_custom_ptr_fn, 16, true)),
            eq(&build_alloc_align(s_custom_ptr_fn, 32, true)),
            "ordinary pointer-returning call arg 16 vs 32 must NOT collide"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "pins all 4 P0-4 pointer-escape paths in both non-React and React equiv hashing"
    )]
    fn propagate_back_str_fails_closed_across_phi_offset_intrinsic_field_and_safe_std_escape() {
        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_alloc = interns.intern_str("__rust_alloc");
        let s_opaque = interns.intern_str("opaque_escape_fn");
        let s_offset = interns.intern_str("offset");
        let s_arith_offset = interns.intern_str("arith_offset");
        let s_vec_from = interns.intern_str("alloc::vec::mires_vec_from_raw");
        let s_box_new = interns.intern_str("mires.host.boxnew");
        let s_r2 = interns.intern_str("display text r2");
        let s_r3 = interns.intern_str("display text r3");
        let ext_bytes = interns.intern_bytes(b"console.log");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("p0_4_escape_fn", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 993,
            },
            instantiation: 0,
        };
        let mk_box_new = CallSemantic::Host(HostPayload::Marker {
            section: s_box_new,
            def: DefinitionId {
                crate_id: 1,
                local_hash: 994,
            },
            helpers: Vec::new(),
        });

        #[derive(Clone, Copy)]
        enum EscapeKind {
            BlockParamPhiCell,
            BlockParamPhiAlloc,
            OffsetIntrinsic(StrId),
            FieldFromSafeStd,
            SafeStdCallEscape,
            BoxNewReturnEscape,
        }

        let build = |title_sid: StrId, kind: EscapeKind| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let ext_ptr = b.param(t_ref_str, OriginId(0));
            let size = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let lit = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(title_sid)),
                t_ref_str,
                OriginId(0),
            );
            let derefed = b.op(
                FuncBuilder::ENTRY,
                OpKind::Deref(ext_ptr),
                t_ref_str,
                OriginId(0),
            );
            let _ext = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_opaque,
                    },
                    args: vec![derefed],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                },
                t_ref_str,
                OriginId(0),
            );
            let mk_base = |b: &mut FuncBuilder, use_cell: bool| {
                if use_cell {
                    let c = b.cell(t_ref_str, false, OriginId(0));
                    let p = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::RawView {
                            root: Root::Cell(c),
                            path: Vec::new(),
                            mutable: true,
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough { ptr: p, v: lit },
                        OriginId(0),
                    );
                    p
                } else {
                    let a = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_alloc,
                            },
                            args: vec![size],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::GlobalAllocator,
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough { ptr: a, v: lit },
                        OriginId(0),
                    );
                    a
                }
            };
            match kind {
                EscapeKind::BlockParamPhiCell | EscapeKind::BlockParamPhiAlloc => {
                    let p = mk_base(&mut b, matches!(kind, EscapeKind::BlockParamPhiCell));
                    let bb1 = b.block();
                    let p_phi = b.block_param(bb1, t_ref_str, OriginId(0));
                    b.terminate(
                        FuncBuilder::ENTRY,
                        RTerm::Goto(BlockTarget::new(bb1, vec![p])),
                    );
                    b.effect(
                        bb1,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![p_phi],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    b.terminate(bb1, RTerm::Return(Some(ext_ptr)));
                }
                EscapeKind::OffsetIntrinsic(intr_sym) => {
                    let p = mk_base(&mut b, false);
                    let idx = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        }),
                        t_u32,
                        OriginId(0),
                    );
                    let p_off = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Intrinsic {
                            name: intr_sym,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![p, idx],
                            track_caller: CallerLocation::None,
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![p_off],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ext_ptr)));
                }
                EscapeKind::FieldFromSafeStd => {
                    let p = mk_base(&mut b, false);
                    let wrapped = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_vec_from,
                            },
                            args: vec![p],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    let field_ptr = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Field {
                            base: wrapped,
                            variant: None,
                            field: 0,
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![field_ptr],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ext_ptr)));
                }
                EscapeKind::SafeStdCallEscape => {
                    let p = mk_base(&mut b, false);
                    let wrapped = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_vec_from,
                            },
                            args: vec![p],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![wrapped],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ext_ptr)));
                }
                EscapeKind::BoxNewReturnEscape => {
                    let p = mk_base(&mut b, false);
                    let boxed = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_box_new,
                            },
                            args: vec![p],
                            track_caller: CallerLocation::None,
                            semantic: mk_box_new.clone(),
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(boxed)));
                }
            }
            b.finish()
        };

        for (label, kind) in [
            ("phi(cell)", EscapeKind::BlockParamPhiCell),
            ("phi(alloc)", EscapeKind::BlockParamPhiAlloc),
            ("intrinsic(offset)", EscapeKind::OffsetIntrinsic(s_offset)),
            (
                "intrinsic(arith_offset)",
                EscapeKind::OffsetIntrinsic(s_arith_offset),
            ),
            ("Field(safe_std)", EscapeKind::FieldFromSafeStd),
            ("safe_std -> opaque", EscapeKind::SafeStdCallEscape),
            ("BoxNew -> Return", EscapeKind::BoxNewReturnEscape),
        ] {
            let f2 = build(s_r2, kind);
            let f3 = build(s_r3, kind);
            assert_ne!(
                compute_non_react_equiv_hash(&item.name, &item, &f2, &interns, tt),
                compute_non_react_equiv_hash(&item.name, &item, &f3, &interns, tt),
                "non-react equiv must fail closed on {label}"
            );
            assert_ne!(
                compute_react_equiv_hash(&item.name, &item, &f2, &interns, tt),
                compute_react_equiv_hash(&item.name, &item, &f3, &interns, tt),
                "react equiv must fail closed on {label}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "pins CellLoad, Aggregate-in-Cell, mut-addr-taken Cell, and precision checks in propagate_back_str"
    )]
    fn propagate_back_str_fails_closed_on_cell_load_and_mut_cell_aliases() {
        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_alloc = interns.intern_str("__rust_alloc");
        let s_opaque = interns.intern_str("opaque_init_ptr");
        let s_copy = interns.intern_str("copy_nonoverlapping");
        let s_obj_lit = interns.intern_str("mires.host.objlit");
        let s_key_a = interns.intern_str("className");
        let s_key_b = interns.intern_str("onKeyDown");
        let s_disp_a = interns.intern_str("hello display alpha");
        let s_disp_b = interns.intern_str("hello display beta");
        let ext_bytes = interns.intern_bytes(b"console.log");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item = mk_item("p1_cell_load_fn", Arc::clone(&interns));
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 996,
            },
            instantiation: 0,
        };
        let mk_obj_lit = CallSemantic::Host(HostPayload::Marker {
            section: s_obj_lit,
            def: DefinitionId {
                crate_id: 1,
                local_hash: 997,
            },
            helpers: Vec::new(),
        });

        #[derive(Clone, Copy)]
        enum Case {
            /// CellLoad(c_buf) -> StoreThrough; second CellLoad(c_buf) -> Host(Extern)
            CellLoadSiblingSens,
            /// CellLoad(c_buf) -> StoreThrough; stored v_alloc -> Host(Extern) directly
            CellLoadStoredAllocSens,
            /// Aggregate([v_alloc]) in c_buf; Field(CellLoad(c_buf), 0) -> CopyNonOverlapping
            AggregateInCellFieldCopy,
            /// StoreThrough(&mut c_buf, v_alloc) (empty cell_stores, mut_addr_taken); CellLoad(c_buf) -> StoreThrough
            MutAddrTakenStoreThroughAlias,
            /// init_ptr(&mut c_buf, p_ext); CellLoad(c_buf) -> StoreThrough; Host(Extern, [p_ext])
            MutAddrTakenCallInitParamAlias,
            /// Negative precision check: unescaped local cell holding fresh alloc + unrelated ObjLit
            UnescapedCellFreshAllocPrecision,
        }

        let build = |lit_sid: StrId, case: Case| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![t_ref_str],
                    result: t_ref_str,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p_ext = b.param(t_ref_str, OriginId(0));
            let size = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let lit = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(lit_sid)),
                t_ref_str,
                OriginId(0),
            );
            let v_alloc = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_alloc,
                    },
                    args: vec![size],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::GlobalAllocator,
                },
                t_ref_str,
                OriginId(0),
            );
            let c_buf = b.cell(t_ref_str, false, OriginId(0));
            let ret = match case {
                Case::CellLoadSiblingSens => {
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::CellStore {
                            cell: c_buf,
                            v: v_alloc,
                        },
                        OriginId(0),
                    );
                    let p1 = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::CellLoad(c_buf),
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough { ptr: p1, v: lit },
                        OriginId(0),
                    );
                    let p2 = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::CellLoad(c_buf),
                        t_ref_str,
                        OriginId(0),
                    );
                    b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![p2],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                        },
                        t_ref_str,
                        OriginId(0),
                    )
                }
                Case::CellLoadStoredAllocSens => {
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::CellStore {
                            cell: c_buf,
                            v: v_alloc,
                        },
                        OriginId(0),
                    );
                    let p1 = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::CellLoad(c_buf),
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough { ptr: p1, v: lit },
                        OriginId(0),
                    );
                    b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![v_alloc],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                        },
                        t_ref_str,
                        OriginId(0),
                    )
                }
                Case::AggregateInCellFieldCopy => {
                    let agg = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Aggregate {
                            ty: t_ref_str,
                            variant: 0,
                            active_field: None,
                            fields: vec![v_alloc],
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::CellStore {
                            cell: c_buf,
                            v: agg,
                        },
                        OriginId(0),
                    );
                    let loaded = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::CellLoad(c_buf),
                        t_ref_str,
                        OriginId(0),
                    );
                    let p1 = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Field {
                            base: loaded,
                            variant: None,
                            field: 0,
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Intrinsic {
                            name: s_copy,
                            types: Vec::new(),
                            fallback: None,
                            args: vec![lit, p1, size],
                            track_caller: CallerLocation::None,
                        },
                        OriginId(0),
                    );
                    b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![v_alloc],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                        },
                        t_ref_str,
                        OriginId(0),
                    )
                }
                Case::MutAddrTakenStoreThroughAlias => {
                    let c_addr = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::BorrowView {
                            root: Root::Cell(c_buf),
                            path: Vec::new(),
                            mutable: true,
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough {
                            ptr: c_addr,
                            v: v_alloc,
                        },
                        OriginId(0),
                    );
                    let p1 = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::CellLoad(c_buf),
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough { ptr: p1, v: lit },
                        OriginId(0),
                    );
                    b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![v_alloc],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                        },
                        t_ref_str,
                        OriginId(0),
                    )
                }
                Case::MutAddrTakenCallInitParamAlias => {
                    let c_addr = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::BorrowView {
                            root: Root::Cell(c_buf),
                            path: Vec::new(),
                            mutable: true,
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![c_addr, p_ext],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        OriginId(0),
                    );
                    let p1 = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::CellLoad(c_buf),
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough { ptr: p1, v: lit },
                        OriginId(0),
                    );
                    b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_opaque,
                            },
                            args: vec![p_ext],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                        },
                        t_ref_str,
                        OriginId(0),
                    )
                }
                Case::UnescapedCellFreshAllocPrecision => {
                    let prop_key = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Str(s_key_a)),
                        t_ref_str,
                        OriginId(0),
                    );
                    let _obj = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_id,
                                link_name: s_obj_lit,
                            },
                            args: vec![prop_key, size],
                            track_caller: CallerLocation::None,
                            semantic: mk_obj_lit.clone(),
                        },
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::CellStore {
                            cell: c_buf,
                            v: v_alloc,
                        },
                        OriginId(0),
                    );
                    let p1 = b.op(
                        FuncBuilder::ENTRY,
                        OpKind::CellLoad(c_buf),
                        t_ref_str,
                        OriginId(0),
                    );
                    b.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough { ptr: p1, v: lit },
                        OriginId(0),
                    );
                    b.op(
                        FuncBuilder::ENTRY,
                        OpKind::CellLoad(c_buf),
                        t_ref_str,
                        OriginId(0),
                    )
                }
            };
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ret)));
            b.finish()
        };

        for (label, case) in [
            ("CellLoad sibling sens", Case::CellLoadSiblingSens),
            ("CellLoad stored alloc sens", Case::CellLoadStoredAllocSens),
            (
                "Aggregate-in-Cell Field copy",
                Case::AggregateInCellFieldCopy,
            ),
            (
                "mut_addr_taken StoreThrough alias",
                Case::MutAddrTakenStoreThroughAlias,
            ),
            (
                "mut_addr_taken Call init param alias",
                Case::MutAddrTakenCallInitParamAlias,
            ),
        ] {
            let fa = build(s_key_a, case);
            let fb = build(s_key_b, case);
            assert_ne!(
                compute_non_react_equiv_hash(&item.name, &item, &fa, &interns, tt),
                compute_non_react_equiv_hash(&item.name, &item, &fb, &interns, tt),
                "non-react equiv must fail closed on {label}"
            );
            assert_ne!(
                compute_react_equiv_hash(&item.name, &item, &fa, &interns, tt),
                compute_react_equiv_hash(&item.name, &item, &fb, &interns, tt),
                "react equiv must fail closed on {label}"
            );
        }

        // Unescaped local cell holding fresh alloc alongside unrelated ObjLit still erases display text.
        let fa = build(s_disp_a, Case::UnescapedCellFreshAllocPrecision);
        let fb = build(s_disp_b, Case::UnescapedCellFreshAllocPrecision);
        assert_eq!(
            compute_non_react_equiv_hash(&item.name, &item, &fa, &interns, tt),
            compute_non_react_equiv_hash(&item.name, &item, &fb, &interns, tt),
            "non-react equiv should preserve display-text erasure for unescaped CellLoad of fresh alloc"
        );
        assert_eq!(
            compute_react_equiv_hash(&item.name, &item, &fa, &interns, tt),
            compute_react_equiv_hash(&item.name, &item, &fb, &interns, tt),
            "react equiv should preserve display-text erasure for unescaped CellLoad of fresh alloc"
        );
    }

    #[test]
    fn p1_8_callee_semantic_cache_key_and_unreachable_0arg_const_candidate() {
        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_callee = interns.intern_str("helper_callee");
        let s_display_name = interns.intern_str("displayName");
        let s_refresh = interns.intern_str("window.__miresRefreshRegister(C)");
        let s_plain = interns.intern_str("Normal Display Text");
        let interns = Arc::new(interns);
        let tt = hash_single_interns(&interns, false).0;
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 995,
            },
            instantiation: 0,
        };
        let caller_name = JsName::new("p1_8_caller".to_owned());
        let caller_item = mk_item(caller_name.as_str(), Arc::clone(&interns));

        let build_call_arg = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let r = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id,
                        link_name: s_callee,
                    },
                    args: vec![c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            b.finish()
        };

        // 1. `callee_body_is_ordinary`: undecoded `SummaryOnly` (`semantic() == None`) MUST fail closed.
        let summary_only_table = BTreeMap::from([
            (caller_name.clone(), caller_item.clone()),
            (
                JsName::new("helper_callee".to_owned()),
                mk_item("helper_callee", Arc::clone(&interns)),
            ),
        ]);
        assert_ne!(
            compute_non_react_equiv_hash_with_table(
                &caller_name,
                &caller_item,
                &build_call_arg(17),
                &interns,
                tt,
                Some(&summary_only_table),
            ),
            compute_non_react_equiv_hash_with_table(
                &caller_name,
                &caller_item,
                &build_call_arg(19),
                &interns,
                tt,
                Some(&summary_only_table),
            ),
            "undecoded SummaryOnly callee (semantic == None) must fail closed"
        );

        // 2. `fn_equiv_by_exact` cache isolation: mutating callee semantic from `Ordinary` to
        //    `JsExportOut` while caller `exact` is unchanged MUST NOT return a stale cached equiv!
        let ram_cache = PostOB1MemCache::new();
        let ord_table = BTreeMap::from([
            (caller_name.clone(), caller_item.clone()),
            (
                JsName::new("helper_callee".to_owned()),
                mk_item_with_semantic(
                    "helper_callee",
                    Arc::clone(&interns),
                    BodySemantic::Ordinary,
                    t_u32,
                ),
            ),
        ]);
        let export_table = BTreeMap::from([
            (caller_name.clone(), caller_item.clone()),
            (
                JsName::new("helper_callee".to_owned()),
                mk_item_with_semantic(
                    "helper_callee",
                    Arc::clone(&interns),
                    BodySemantic::JsExportOut,
                    t_u32,
                ),
            ),
        ]);
        let funcs_17: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(caller_name.clone(), Ok(build_call_arg(17)))]);
        let funcs_19: BTreeMap<JsName, Result<Func, Decline>> =
            BTreeMap::from([(caller_name.clone(), Ok(build_call_arg(19)))]);

        let mut d_ord_17 = StageFnDigests::compute(&ord_table, &funcs_17, None);
        let mut d_ord_19 = StageFnDigests::compute(&ord_table, &funcs_19, None);
        let eq_ord_17 =
            d_ord_17.get_or_compute_all_equiv_cached(&ord_table, &funcs_17, Some(&ram_cache));
        let eq_ord_19 =
            d_ord_19.get_or_compute_all_equiv_cached(&ord_table, &funcs_19, Some(&ram_cache));
        assert_eq!(eq_ord_17[&caller_name], eq_ord_19[&caller_name]);

        // Now reuse the SAME `ram_cache` with `export_table`: caller's `exact` is identical, yet
        // `helper_callee` is no longer `BodySemantic::Ordinary`!
        let mut d_exp_17 = StageFnDigests::compute(&export_table, &funcs_17, None);
        let mut d_exp_19 = StageFnDigests::compute(&export_table, &funcs_19, None);
        assert_eq!(
            d_exp_17.exact_of(&caller_name),
            d_ord_17.exact_of(&caller_name)
        );
        let eq_exp_17 =
            d_exp_17.get_or_compute_all_equiv_cached(&export_table, &funcs_17, Some(&ram_cache));
        let eq_exp_19 =
            d_exp_19.get_or_compute_all_equiv_cached(&export_table, &funcs_19, Some(&ram_cache));
        assert_ne!(
            eq_exp_17[&caller_name], eq_exp_19[&caller_name],
            "fn_equiv_by_exact must NOT return stale table-dependent equiv when callee semantic changes"
        );

        // 3. `is_pure_const_0arg_candidate`: 0-arg const fn with an unreachable dead block
        //    containing `Binary::Add` must still be recognized as a 0-arg pure const candidate!
        let build_0arg_with_dead_block = |lit: u128| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            let dead = b.block();
            let d1 = b.op(
                dead,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let sum = b.op(
                dead,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: d1,
                    r: d1,
                    ty: t_u32,
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(dead, RTerm::Return(Some(sum)));
            b.finish()
        };
        assert_ne!(
            compute_non_react_equiv_hash(
                &caller_name,
                &caller_item,
                &build_0arg_with_dead_block(17),
                &interns,
                tt,
            ),
            compute_non_react_equiv_hash(
                &caller_name,
                &caller_item,
                &build_0arg_with_dead_block(19),
                &interns,
                tt,
            ),
            "0-arg const fn with unreachable dead block must not erase returned constant"
        );

        // 4. P2-6: React equiv must preserve `"displayName"` and `*__miresRefreshRegister*`.
        let build_str_ret = |sid: StrId| {
            let mut b = FuncBuilder::new(
                item_id,
                Signature {
                    arguments: vec![],
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let s = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
            b.finish()
        };
        let h_plain = compute_react_equiv_hash(
            &caller_name,
            &caller_item,
            &build_str_ret(s_plain),
            &interns,
            tt,
        );
        assert_ne!(
            h_plain,
            compute_react_equiv_hash(
                &caller_name,
                &caller_item,
                &build_str_ret(s_display_name),
                &interns,
                tt,
            ),
            "displayName must be treated as a React reserved key string"
        );
        assert_ne!(
            h_plain,
            compute_react_equiv_hash(
                &caller_name,
                &caller_item,
                &build_str_ret(s_refresh),
                &interns,
                tt,
            ),
            "strings containing __miresRefreshRegister must be preserved in React equiv"
        );
    }

    #[test]
    fn post_o_cache_trim_to_bytes_drains_all_subcaches_including_mutex_fields_without_deadlock() {
        let cache = PostOB1MemCache::new();
        cache
            .field_effects_opt_snapshot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                Hash128::of(b"fe-opt-snap"),
                Arc::new(CachedFieldEffectsOptSnapshot {
                    fn_local_raw_hashes: Arc::new(BTreeMap::new()),
                    modified_funcs: BTreeMap::new(),
                    modified_fn_digests: BTreeMap::new(),
                    unchanged_nonzero_stats: Vec::new(),
                }),
                4096,
            );
        cache.insert_universe_by_arc(
            Arc::new(Interns::default()),
            UniverseTypeTable {
                header_hash: Hash128::of(b"hdr"),
                entries: Arc::from([]),
                full_canon: Hash128::of(b"canon"),
            },
            None,
        );
        cache.insert_non_fn_closure_digests_batch([(Hash128::of(b"nf"), Hash128::of(b"v"))]);

        let before = cache.estimated_bytes();
        assert!(
            before >= 8192,
            "expected field_effects_opt_snapshot + universe_by_arc weight, got {before}"
        );
        let freed = cache.trim_to_bytes(0);
        assert_eq!(freed, before);
        assert_eq!(cache.estimated_bytes(), 0);
    }

    #[test]
    fn probe_native_types_invalidates_on_constant_edit_in_retain_closure_or_body_dep() {
        let (mut interns, t_u32, _t_f64, _t_str, _t_ref_str) = mk_basic_interns();
        let t_bool = TypeId(5);
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).expect("non-zero")),
            js: JsFacts::plain(t_bool),
        });
        let interns = Arc::new(interns);

        let build_ne_pred = |local_hash: u64, lit: u128| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_u32],
                    result: t_bool,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let p = b.param(t_u32, OriginId(0));
            let c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: lit,
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let cmp = b.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Ne,
                    l: p,
                    r: c,
                    ty: t_u32,
                },
                t_bool,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cmp)));
            b.finish()
        };

        let retain_fn = JsName::new("hashset_retain".to_owned());
        let closure_fn = JsName::new("retain_pred_closure".to_owned());
        let unrelated_fn = JsName::new("unrelated_user_fn".to_owned());
        let table = BTreeMap::from([
            (
                retain_fn.clone(),
                mk_item(retain_fn.as_str(), Arc::clone(&interns)),
            ),
            (
                closure_fn.clone(),
                mk_item(closure_fn.as_str(), Arc::clone(&interns)),
            ),
            (
                unrelated_fn.clone(),
                mk_item(unrelated_fn.as_str(), Arc::clone(&interns)),
            ),
        ]);
        let live = BTreeSet::from([retain_fn.clone(), closure_fn.clone(), unrelated_fn.clone()]);

        let funcs_v1: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (retain_fn.clone(), Ok(build_ne_pred(1, 19))),
            (closure_fn.clone(), Ok(build_ne_pred(2, 19))),
            (unrelated_fn.clone(), Ok(build_ne_pred(3, 19))),
        ]);

        let cache = PostOB1MemCache::new();
        let mut d1 =
            StageFnDigests::compute_pre_o_cached(&table, &funcs_v1, &cache, &[], |_, _| None);
        let env1 = d1.universes_digest(&live);
        let eq1 = d1.get_or_compute_all_equiv_cached(&table, &funcs_v1, Some(&cache));
        let eq_closure_1 = d1.equiv_for_fn(&closure_fn, &table, &funcs_v1);
        let eq_retain_1 = d1.equiv_for_fn(&retain_fn, &table, &funcs_v1);
        let eq_unrelated_1 = d1.equiv_for_fn(&unrelated_fn, &table, &funcs_v1);

        let mut outcome = ReprOutcome::default();
        outcome.bodies.insert(
            retain_fn.clone(),
            NativeBody {
                parameters: vec!["$native0".to_owned(), "$native1".to_owned()],
                statements: Vec::new(),
            },
        );
        outcome.exact_body_deps.insert(closure_fn.clone());
        cache.insert_native_types(
            env1,
            Arc::clone(&d1.exact),
            eq1,
            |_, _| None,
            Arc::new(outcome),
        );

        // 1. Editing `19 -> 29` in a retain predicate closure keeps its constant-erasing `equiv`
        //    identical, yet `probe_native_types` MUST miss because `closure_fn` is in
        //    `outcome.exact_body_deps`.
        let funcs_edit_closure: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (retain_fn.clone(), Ok(build_ne_pred(1, 19))),
            (closure_fn.clone(), Ok(build_ne_pred(2, 29))),
            (unrelated_fn.clone(), Ok(build_ne_pred(3, 19))),
        ]);
        let d_closure = StageFnDigests::compute_pre_o_cached(
            &table,
            &funcs_edit_closure,
            &cache,
            &[],
            |_, _| None,
        );
        assert_ne!(d_closure.exact[&closure_fn], d1.exact[&closure_fn]);
        assert_eq!(
            d_closure.equiv_for_fn(&closure_fn, &table, &funcs_edit_closure),
            eq_closure_1,
            "editing 19 -> 29 in `|&x| x != 19` leaves constant-erasing equiv identical"
        );
        assert!(
            cache
                .probe_native_types(
                    d_closure.universes_digest(&live),
                    &d_closure.exact,
                    |_, _| None,
                    |n| d_closure.equiv_for_fn(n, &table, &funcs_edit_closure),
                )
                .is_none(),
            "probe_native_types MUST invalidate when a retain closure constant changes (19 -> 29)"
        );

        // 2. Editing `19 -> 29` in a MIR-inlined `retain` item (`outcome.bodies`) MUST also miss
        //    even when its constant-erasing `equiv` matches.
        let funcs_edit_retain: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (retain_fn.clone(), Ok(build_ne_pred(1, 29))),
            (closure_fn.clone(), Ok(build_ne_pred(2, 19))),
            (unrelated_fn.clone(), Ok(build_ne_pred(3, 19))),
        ]);
        let d_retain = StageFnDigests::compute_pre_o_cached(
            &table,
            &funcs_edit_retain,
            &cache,
            &[],
            |_, _| None,
        );
        assert_ne!(d_retain.exact[&retain_fn], d1.exact[&retain_fn]);
        assert_eq!(
            d_retain.equiv_for_fn(&retain_fn, &table, &funcs_edit_retain),
            eq_retain_1
        );
        assert!(
            cache
                .probe_native_types(
                    d_retain.universes_digest(&live),
                    &d_retain.exact,
                    |_, _| None,
                    |n| d_retain.equiv_for_fn(n, &table, &funcs_edit_retain),
                )
                .is_none(),
            "probe_native_types MUST invalidate when an outcome.bodies item constant changes"
        );

        // 3. Control: editing `19 -> 29` in an unrelated user function MUST still hit cleanly.
        let funcs_edit_unrelated: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
            (retain_fn, Ok(build_ne_pred(1, 19))),
            (closure_fn, Ok(build_ne_pred(2, 19))),
            (unrelated_fn.clone(), Ok(build_ne_pred(3, 29))),
        ]);
        let d_unrelated = StageFnDigests::compute_pre_o_cached(
            &table,
            &funcs_edit_unrelated,
            &cache,
            &[],
            |_, _| None,
        );
        assert_ne!(d_unrelated.exact[&unrelated_fn], d1.exact[&unrelated_fn]);
        assert_eq!(
            d_unrelated.equiv_for_fn(&unrelated_fn, &table, &funcs_edit_unrelated),
            eq_unrelated_1
        );
        assert!(
            cache
                .probe_native_types(
                    d_unrelated.universes_digest(&live),
                    &d_unrelated.exact,
                    |_, _| None,
                    |n| d_unrelated.equiv_for_fn(n, &table, &funcs_edit_unrelated),
                )
                .is_some(),
            "probe_native_types must still hit when only an unrelated user function edits a constant"
        );
    }

    #[test]
    fn equiv_hash_invalidates_on_str_length_change_for_str_ops_while_keeping_display_hits() {
        let (mut interns, t_u32, _t_f64, _t_str, t_ref_str) = mk_basic_interns();
        let s_short = interns.intern_str("ab");
        let s_long = interns.intern_str("abcd");
        let s_len_fn = interns.intern_str("str_len_stub");

        let build_str_len = |sid| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 10,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: Vec::new(),
                    result: t_u32,
                    abi: AbiSignature::default(),
                },
            );
            let lit = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            let len = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 11,
                            },
                            instantiation: 0,
                        },
                        link_name: s_len_fn,
                    },
                    args: vec![lit],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrLen),
                },
                t_u32,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
            b.finish()
        };

        let build_display_return = |sid| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 12,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: Vec::new(),
                    result: t_ref_str,
                    abi: AbiSignature::default(),
                },
            );
            let lit = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Str(sid)),
                t_ref_str,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(lit)));
            b.finish()
        };

        // 1. String flowing into `StrLen` MUST change non-react equiv hash when length changes.
        let interns_arc = Arc::new(interns);
        let fn_name = JsName::new("test_str_fn".to_owned());
        let item = mk_item(fn_name.as_str(), Arc::clone(&interns_arc));
        let tt_digest = Hash128::of(b"tt");
        let f_len_short = build_str_len(s_short);
        let f_len_long = build_str_len(s_long);
        assert_ne!(
            compute_non_react_equiv_hash(&fn_name, &item, &f_len_short, &interns_arc, tt_digest),
            compute_non_react_equiv_hash(&fn_name, &item, &f_len_long, &interns_arc, tt_digest),
            "StrLen on different-length string constants must produce distinct equiv hashes"
        );

        // 2. Plain display string (not flowing into length/search/chars ops) still hits cache!
        let f_disp_short = build_display_return(s_short);
        let f_disp_long = build_display_return(s_long);
        assert_eq!(
            compute_non_react_equiv_hash(&fn_name, &item, &f_disp_short, &interns_arc, tt_digest),
            compute_non_react_equiv_hash(&fn_name, &item, &f_disp_long, &interns_arc, tt_digest),
            "display-only string edit must keep equiv hash identical for fast cache hits"
        );
    }
}
