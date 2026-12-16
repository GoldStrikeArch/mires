//! Interned identifiers and the crate-scope tables they index.
//!
//! Every string, byte blob, function signature, source location, and type a body mentions lives in
//! one of these tables once, and the body carries a small integer id. That is what keeps a body's
//! semantic content free of paths and text (two crates describing the same monomorphic item through
//! different paths still produce equal bodies), and what lets the object format store the tables in
//! one section (S1) and decode bodies lazily.
//!
//! Ids are stable within one [`Interns`]: interning the same value twice returns the same id, and
//! ids are dense in insertion order. Ids from two different [`Interns`] are unrelated; a consumer
//! merging objects re-interns.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{BuildHasher, Hash, Hasher};
use std::marker::PhantomData;
use std::ops::Index;
use std::sync::{Arc, OnceLock};

use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::index_vec::Idx;

use super::origin::{SourceFact, SourceFactId};
use super::types::{
    AdtKind, ExportSchema, SigDescriptor, SigTable, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use super::verify::VerifyError;

/// Deterministic 64-bit FNV-1a hasher with a SplitMix64 finalizer for lookup-index buckets.
struct DeterministicHasher(u64);

impl DeterministicHasher {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }
}

impl Hasher for DeterministicHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn finish(&self) -> u64 {
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

fn hash_key<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = DeterministicHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Indices stored in one hash bucket of a [`HashIndex`], avoiding heap allocation in the common
/// no-collision case.
#[derive(Clone, Debug)]
enum Bucket {
    One(u32),
    Many(Vec<u32>),
}

impl Bucket {
    fn push(&mut self, index: u32) {
        match self {
            Self::One(first) => {
                let first = *first;
                *self = Self::Many(vec![first, index]);
            }
            Self::Many(list) => list.push(index),
        }
    }

    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(one) => std::slice::from_ref(one),
            Self::Many(many) => many.as_slice(),
        }
    }

    /// Removes `index` from the bucket. Returns `true` iff the bucket is now empty.
    fn remove(&mut self, index: u32) -> bool {
        match self {
            Self::One(one) => *one == index,
            Self::Many(list) => {
                if let Some(pos) = list.iter().rposition(|&i| i == index) {
                    list.swap_remove(pos);
                }
                match list.as_slice() {
                    [] => true,
                    &[only] => {
                        *self = Self::One(only);
                        false
                    }
                    _ => false,
                }
            }
        }
    }
}

/// Identity `BuildHasher` for keys that are already SplitMix64-finalized `u64` hashes.
#[derive(Clone, Copy, Debug, Default)]
struct BuildIdentityHasher;

#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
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

impl BuildHasher for BuildIdentityHasher {
    type Hasher = IdentityHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        IdentityHasher(0)
    }
}

/// Compact hash-bucket index mapping a deterministic 64-bit hash to table indices without owning a
/// second copy of the indexed values.
#[derive(Clone, Debug, Default)]
struct HashIndex {
    #[expect(
        clippy::disallowed_types,
        reason = "private O(1) lookup index over ordered Vec entries; never iterated or serialized"
    )]
    buckets: std::collections::HashMap<u64, Bucket, BuildIdentityHasher>,
}

impl HashIndex {
    fn clear(&mut self) {
        self.buckets.clear();
    }

    fn reset(&mut self, capacity: usize) {
        self.buckets.clear();
        self.buckets.reserve(capacity);
    }

    #[inline]
    fn find(&self, hash: u64, mut matches: impl FnMut(u32) -> bool) -> Option<u32> {
        let bucket = self.buckets.get(&hash)?;
        bucket.as_slice().iter().copied().find(|&idx| matches(idx))
    }

    fn insert(&mut self, hash: u64, index: u32) {
        self.buckets
            .entry(hash)
            .and_modify(|bucket| bucket.push(index))
            .or_insert(Bucket::One(index));
    }

    fn remove(&mut self, hash: u64, index: u32) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) = self.buckets.entry(hash) {
            if entry.get_mut().remove(index) {
                entry.remove();
            }
        }
    }
}

fn build_hash_index<T: Eq + Hash>(entries: &[T]) -> HashIndex {
    let mut index = HashIndex::default();
    index.reset(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        let hash = hash_key(entry);
        if index
            .find(hash, |existing| entries[existing as usize] == *entry)
            .is_none()
        {
            index.insert(hash, u32::try_from(idx).expect("InternPool overflows u32"));
        }
    }
    index
}

struct InternPoolBase<T> {
    entries: Vec<T>,
    index: OnceLock<HashIndex>,
}

/// Deterministic insertion-order iterator over an [`InternPool`]'s base and delta entries.
#[derive(Clone, Debug)]
pub struct InternPoolIter<'a, T> {
    base: std::slice::Iter<'a, T>,
    extra: std::slice::Iter<'a, T>,
}

impl<'a, T> Iterator for InternPoolIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.base.next().or_else(|| self.extra.next())
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.base.len() + self.extra.len();
        (len, Some(len))
    }
}

impl<'a, T> DoubleEndedIterator for InternPoolIter<'a, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.extra.next_back().or_else(|| self.base.next_back())
    }
}

impl<T> ExactSizeIterator for InternPoolIter<'_, T> {
    #[inline]
    fn len(&self) -> usize {
        self.base.len() + self.extra.len()
    }
}

impl<T> std::iter::FusedIterator for InternPoolIter<'_, T> {}

/// An append-only interning pool indexed by a typed identifier `Id`.
///
/// Decoded pools keep a shared [`Arc`] base whose deduplicating hash index is built lazily on first
/// lookup/interning. Cloning shares the base in O(1), and mutating a shared clone appends into a
/// small per-clone delta overlay (`extra` / `extra_index`) so rollbacks and speculative clones
/// never copy the base table.
pub struct InternPool<Id, T> {
    base: Arc<InternPoolBase<T>>,
    extra: Vec<T>,
    extra_index: HashIndex,
    _id: PhantomData<fn(&Id)>,
}

impl<Id, T> InternPool<Id, T> {
    pub fn new() -> Self {
        Self {
            base: Arc::new(InternPoolBase {
                entries: Vec::new(),
                index: OnceLock::new(),
            }),
            extra: Vec::new(),
            extra_index: HashIndex::default(),
            _id: PhantomData,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.base.entries.len() + self.extra.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.base.entries.is_empty() && self.extra.is_empty()
    }

    pub fn iter(&self) -> InternPoolIter<'_, T> {
        InternPoolIter {
            base: self.base.entries.iter(),
            extra: self.extra.iter(),
        }
    }

    pub fn iter_from(&self, start: usize) -> InternPoolIter<'_, T> {
        let base_len = self.base.entries.len();
        if start <= base_len {
            InternPoolIter {
                base: self.base.entries[start..].iter(),
                extra: self.extra.iter(),
            }
        } else {
            let extra_start = (start - base_len).min(self.extra.len());
            InternPoolIter {
                base: [].iter(),
                extra: self.extra[extra_start..].iter(),
            }
        }
    }
}

impl<Id: Idx, T> InternPool<Id, T> {
    #[inline]
    pub fn get_id(&self, id: Id) -> Option<&T> {
        let idx = id.index();
        let base_len = self.base.entries.len();
        if idx < base_len {
            self.base.entries.get(idx)
        } else {
            self.extra.get(idx - base_len)
        }
    }
}

impl<Id: Idx, T: Eq + Hash> InternPool<Id, T> {
    /// Builds a pool from existing entries; the lookup index is constructed lazily on first lookup
    /// or interning (first occurrence wins).
    pub fn from_entries(entries: Vec<T>) -> Self {
        Self {
            base: Arc::new(InternPoolBase {
                entries,
                index: OnceLock::new(),
            }),
            extra: Vec::new(),
            extra_index: HashIndex::default(),
            _id: PhantomData,
        }
    }

    fn base_index(&self) -> &HashIndex {
        self.base
            .index
            .get_or_init(|| build_hash_index(&self.base.entries))
    }

    pub fn find<Q>(&self, value: &Q) -> Option<Id>
    where
        T: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = hash_key(value);
        if !self.base.entries.is_empty() {
            if let Some(idx) = self.base_index().find(hash, |idx| {
                self.base.entries.get(idx as usize).map(Borrow::borrow) == Some(value)
            }) {
                return Some(Id::new(idx as usize));
            }
        }
        if !self.extra.is_empty() {
            if let Some(rel) = self.extra_index.find(hash, |rel| {
                self.extra.get(rel as usize).map(Borrow::borrow) == Some(value)
            }) {
                return Some(Id::new(self.base.entries.len() + rel as usize));
            }
        }
        None
    }

    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        T: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.find(value).is_some()
    }

    fn push_missing(&mut self, hash: u64, value: T) -> Id {
        if self.extra.is_empty() {
            if let Some(base) = Arc::get_mut(&mut self.base) {
                let idx = u32::try_from(base.entries.len()).expect("InternPool overflows u32");
                base.index.get_or_init(|| build_hash_index(&base.entries));
                let index = base
                    .index
                    .get_mut()
                    .expect("invariant: base index initialized");
                base.entries.push(value);
                index.insert(hash, idx);
                return Id::new(idx as usize);
            }
        }
        let id_idx = u32::try_from(self.len()).expect("InternPool overflows u32");
        let rel_idx = u32::try_from(self.extra.len()).expect("InternPool overflows u32");
        self.extra.push(value);
        self.extra_index.insert(hash, rel_idx);
        Id::new(id_idx as usize)
    }

    pub fn intern_borrowed<Q>(&mut self, value: &Q) -> Id
    where
        T: Borrow<Q>,
        Q: Hash + Eq + ToOwned<Owned = T> + ?Sized,
    {
        let hash = hash_key(value);
        if !self.base.entries.is_empty() {
            if let Some(idx) = self.base_index().find(hash, |idx| {
                self.base.entries.get(idx as usize).map(Borrow::borrow) == Some(value)
            }) {
                return Id::new(idx as usize);
            }
        }
        if !self.extra.is_empty() {
            if let Some(rel) = self.extra_index.find(hash, |rel| {
                self.extra.get(rel as usize).map(Borrow::borrow) == Some(value)
            }) {
                return Id::new(self.base.entries.len() + rel as usize);
            }
        }
        self.push_missing(hash, value.to_owned())
    }

    pub fn intern(&mut self, value: T) -> Id {
        let hash = hash_key(&value);
        if !self.base.entries.is_empty() {
            if let Some(idx) = self.base_index().find(hash, |idx| {
                self.base.entries.get(idx as usize) == Some(&value)
            }) {
                return Id::new(idx as usize);
            }
        }
        if !self.extra.is_empty() {
            if let Some(rel) = self
                .extra_index
                .find(hash, |rel| self.extra.get(rel as usize) == Some(&value))
            {
                return Id::new(self.base.entries.len() + rel as usize);
            }
        }
        self.push_missing(hash, value)
    }

    /// Truncates the pool to `len` entries, keeping its lookup index in sync.
    ///
    /// Truncations at or above `base.len()` touch only the delta overlay in O(|delta|) without
    /// cloning or mutating the shared base.
    pub fn truncate(&mut self, len: usize)
    where
        T: Clone,
    {
        let old_len = self.len();
        if len >= old_len {
            return;
        }
        let base_len = self.base.entries.len();
        if len >= base_len {
            let new_extra_len = len - base_len;
            if new_extra_len == 0 {
                self.extra.clear();
                self.extra_index.clear();
            } else {
                let old_extra_len = self.extra.len();
                if old_extra_len - new_extra_len < old_extra_len / 4 {
                    for idx in (new_extra_len..old_extra_len).rev() {
                        let hash = hash_key(&self.extra[idx]);
                        self.extra_index
                            .remove(hash, u32::try_from(idx).expect("InternPool overflows u32"));
                    }
                    self.extra.truncate(new_extra_len);
                } else {
                    self.extra.truncate(new_extra_len);
                    self.extra_index = build_hash_index(&self.extra);
                }
            }
            return;
        }
        self.extra.clear();
        self.extra_index.clear();
        if let Some(base) = Arc::get_mut(&mut self.base) {
            let old_base_len = base.entries.len();
            if let Some(index) = base.index.get_mut() {
                if old_base_len - len < old_base_len / 4 {
                    for idx in (len..old_base_len).rev() {
                        let hash = hash_key(&base.entries[idx]);
                        index.remove(hash, u32::try_from(idx).expect("InternPool overflows u32"));
                    }
                    base.entries.truncate(len);
                } else {
                    base.entries.truncate(len);
                    base.index = OnceLock::new();
                }
            } else {
                base.entries.truncate(len);
            }
        } else {
            let entries = self.base.entries[..len].to_vec();
            self.base = Arc::new(InternPoolBase {
                entries,
                index: OnceLock::new(),
            });
        }
    }
}

impl<Id, T> Default for InternPool<Id, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Id, T: Clone> Clone for InternPool<Id, T> {
    fn clone(&self) -> Self {
        let (extra, extra_index) = if self.extra.is_empty() {
            (Vec::new(), HashIndex::default())
        } else {
            (self.extra.clone(), self.extra_index.clone())
        };
        Self {
            base: Arc::clone(&self.base),
            extra,
            extra_index,
            _id: PhantomData,
        }
    }
}

impl<Id, T: fmt::Debug> fmt::Debug for InternPool<Id, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<Id, T: PartialEq> PartialEq for InternPool<Id, T> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl<Id, T: Eq> Eq for InternPool<Id, T> {}

impl<Id: Idx, T> Index<Id> for InternPool<Id, T> {
    type Output = T;

    fn index(&self, id: Id) -> &Self::Output {
        self.get_id(id).expect("InternPool index out of bounds")
    }
}

impl<Id, T: Serialize> Serialize for InternPool<Id, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        for entry in self.iter() {
            seq.serialize_element(entry)?;
        }
        seq.end()
    }
}

impl<'de, Id: Idx, T: Eq + Hash + Deserialize<'de>> Deserialize<'de> for InternPool<Id, T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<T>::deserialize(deserializer).map(Self::from_entries)
    }
}

/// An interned string: an index into [`Interns::strings`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct StrId(pub u32);

impl Idx for StrId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("StrId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// An interned byte blob: an index into [`Interns::bytes`].
///
/// Host payloads (`js!{}` block sections, `#[js_extern]` descriptors) are bytes rather than
/// strings so a malformed section is a decline at lowering time, never a decode failure.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct BytesId(pub u32);

impl Idx for BytesId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("BytesId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// An interned function signature: an index into [`Interns::sigs`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SigId(pub u32);

impl Idx for SigId {
    fn new(idx: usize) -> Self {
        Self(u32::try_from(idx).expect("SigId overflows u32"))
    }

    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Snapshot of append-only [`Interns`] pool lengths for transactional rollback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InternsCheckpoint {
    strings: usize,
    bytes: usize,
    sigs: usize,
    source_facts: usize,
}

/// Full snapshot of all append-only [`Interns`] tables, [`TypeTable`] tail length, and
/// `sentinel_none` presence for O(delta) transactional rollback and delta extraction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FullInternsCheckpoint {
    strings: usize,
    bytes: usize,
    sigs: usize,
    source_facts: usize,
    types: usize,
    sentinel_was_none: bool,
    err_box_was_none: bool,
}

impl FullInternsCheckpoint {
    #[must_use]
    pub const fn strings(self) -> usize {
        self.strings
    }

    #[must_use]
    pub const fn bytes(self) -> usize {
        self.bytes
    }

    #[must_use]
    pub const fn sigs(self) -> usize {
        self.sigs
    }

    #[must_use]
    pub const fn source_facts(self) -> usize {
        self.source_facts
    }

    #[must_use]
    pub const fn types(self) -> usize {
        self.types
    }

    #[must_use]
    pub const fn sentinel_was_none(self) -> bool {
        self.sentinel_was_none
    }

    #[must_use]
    pub const fn err_box_was_none(self) -> bool {
        self.err_box_was_none
    }
}

/// The crate-scope tables every body of one object refers into.
///
/// Built once per codegen unit by the encoder and written as object section S1. Read accessors
/// return `Option` so a stale or foreign id is an error the caller reports rather than a panic.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct Interns {
    /// Indexed by [`StrId`].
    pub strings: InternPool<StrId, String>,
    /// Indexed by [`BytesId`].
    pub bytes: InternPool<BytesId, Vec<u8>>,
    /// Indexed by [`SigId`].
    pub sigs: SigTable,
    /// Indexed by [`SourceFactId`].
    pub source_facts: InternPool<SourceFactId, SourceFact>,
    /// Keyed by [`TypeId`], sorted.
    pub types: TypeTable,
    /// Per-ADT export/codec metadata (`#[js(...)]` / `#[js_export(...)]`), keyed by [`TypeId`].
    pub export_schemas: BTreeMap<TypeId, ExportSchema>,
}

impl Interns {
    /// Empty tables.
    pub fn new() -> Self {
        Self::default()
    }

    /// Captures the current append-only pool lengths so speculative imports can roll back cleanly.
    pub fn checkpoint(&self) -> InternsCheckpoint {
        InternsCheckpoint {
            strings: self.strings.len(),
            bytes: self.bytes.len(),
            sigs: self.sigs.len(),
            source_facts: self.source_facts.len(),
        }
    }

    /// Rolls back all append-only pools to `checkpoint`, updating lookup indices only for pools
    /// that actually grew.
    pub fn rollback(&mut self, checkpoint: InternsCheckpoint) {
        self.strings.truncate(checkpoint.strings);
        self.bytes.truncate(checkpoint.bytes);
        self.sigs.truncate(checkpoint.sigs);
        self.source_facts.truncate(checkpoint.source_facts);
    }

    /// Captures all append-only pool lengths, the [`TypeTable`] tail length, and `sentinel_none`
    /// presence for O(delta) rollback and delta extraction.
    #[must_use]
    pub fn checkpoint_full(&self) -> FullInternsCheckpoint {
        FullInternsCheckpoint {
            strings: self.strings.len(),
            bytes: self.bytes.len(),
            sigs: self.sigs.len(),
            source_facts: self.source_facts.len(),
            types: self.types.len(),
            sentinel_was_none: self.types.sentinel_none().is_none(),
            err_box_was_none: self.types.err_box_ctor().is_none(),
        }
    }

    /// Rolls back all pools, appended [`TypeTable`] entries and specialized enum overlays,
    /// `sentinel_none`, `err_box_ctor`, and `added_export_schemas` to `mark` in O(delta) time.
    pub fn rollback_full(&mut self, mark: FullInternsCheckpoint, added_export_schemas: &[TypeId]) {
        self.strings.truncate(mark.strings);
        self.bytes.truncate(mark.bytes);
        self.sigs.truncate(mark.sigs);
        self.source_facts.truncate(mark.source_facts);
        self.types
            .truncate_with_err_box(mark.types, mark.sentinel_was_none, mark.err_box_was_none);
        for id in added_export_schemas {
            self.export_schemas.remove(id);
        }
    }

    /// The id of `value`, interning it on first use.
    pub fn intern_str(&mut self, value: &str) -> StrId {
        self.strings.intern_borrowed(value)
    }

    /// The id of `value`, interning it on first use.
    pub fn intern_bytes(&mut self, value: &[u8]) -> BytesId {
        self.bytes.intern_borrowed(value)
    }

    /// The id of `sig`, interning it on first use.
    pub fn intern_sig(&mut self, sig: SigDescriptor) -> SigId {
        self.sigs.intern(sig)
    }

    /// The id of `fact`, interning it on first use.
    pub fn intern_source_fact(&mut self, fact: SourceFact) -> SourceFactId {
        self.source_facts.intern(fact)
    }

    /// Records a type descriptor under its own id.
    ///
    /// A descriptor already present is left alone: two encodings of one type are equal by
    /// construction, and the first one wins. Returns whether the descriptor was new.
    pub fn intern_type(&mut self, descriptor: TypeDescriptor) -> bool {
        self.types.insert(descriptor)
    }

    /// Whether the type table already describes `id`.
    ///
    /// The encoder inserts a placeholder before walking a type's components so a recursive
    /// nominal type terminates; this is the check it makes first.
    #[inline]
    pub fn has_type(&self, id: TypeId) -> bool {
        self.types.contains(id)
    }

    #[inline]
    pub fn str(&self, id: StrId) -> Option<&str> {
        self.strings.get_id(id).map(String::as_str)
    }

    /// Returns the canonical [`StrId`] of `value` if it is already interned.
    pub fn str_id(&self, value: &str) -> Option<StrId> {
        self.strings.find(value)
    }

    /// Whether `value` is one of [`Self::strings`].
    pub fn contains_str(&self, value: &str) -> bool {
        self.strings.contains(value)
    }

    /// Number of interned strings.
    pub fn strings_len(&self) -> usize {
        self.strings.len()
    }

    /// Iterates over all interned strings in insertion order.
    pub fn iter_strings(&self) -> impl DoubleEndedIterator<Item = &str> + ExactSizeIterator {
        self.strings.iter().map(String::as_str)
    }

    #[inline]
    pub fn bytes(&self, id: BytesId) -> Option<&[u8]> {
        self.bytes.get_id(id).map(Vec::as_slice)
    }

    #[inline]
    pub fn sig(&self, id: SigId) -> Option<&SigDescriptor> {
        self.sigs.get(id)
    }

    #[inline]
    pub fn source_fact(&self, id: SourceFactId) -> Option<&SourceFact> {
        self.source_facts.get_id(id)
    }

    #[inline]
    pub fn ty(&self, id: TypeId) -> Option<&TypeDescriptor> {
        self.types.get(id)
    }

    /// Records a per-ADT export/codec schema under `id` if non-empty and not already present.
    pub fn intern_export_schema(&mut self, id: TypeId, schema: ExportSchema) {
        if !schema.is_empty() {
            self.export_schemas.entry(id).or_insert(schema);
        }
    }

    /// Returns the per-ADT export/codec schema for `id`, if any.
    pub fn export_schema(&self, id: TypeId) -> Option<&ExportSchema> {
        self.export_schemas.get(&id)
    }

    /// Verifies that every entry in [`Self::export_schemas`] references an existing ADT type,
    /// contains unique variant/field/rename keys, and names valid interned strings/item link names.
    pub fn verify_export_schemas(&self) -> Result<(), VerifyError> {
        for (&ty_id, schema) in &self.export_schemas {
            let desc = self.types.require(ty_id, "export schema")?;
            if !matches!(desc.kind, TypeKind::Adt { .. }) {
                return Err(VerifyError::new(
                    "late-IR export schema attached to a non-ADT type",
                ));
            }
            schema.verify_keys()?;
            for &(_, name_id) in &schema.variant_names {
                if self.str(name_id).is_none() {
                    return Err(VerifyError::new(format!(
                        "late-IR export schema references missing variant name string {}",
                        name_id.0
                    )));
                }
            }
            for &(_, _, policy) in &schema.fields {
                if let Some(name_id) = policy.rename() {
                    if self.str(name_id).is_none() {
                        return Err(VerifyError::new(format!(
                            "late-IR export schema references missing field name string {}",
                            name_id.0
                        )));
                    }
                }
                if let Some(default_fn) = policy.default_fn() {
                    match self.str(default_fn.link_name) {
                        Some(name) if !name.is_empty() => {}
                        Some(_) => {
                            return Err(VerifyError::new(
                                "late-IR export schema default_fn has an empty link name",
                            ));
                        }
                        None => {
                            return Err(VerifyError::new(format!(
                                "late-IR export schema default_fn references missing string {}",
                                default_fn.link_name.0
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Collects all `Default::default` link-name `StrId`s referenced by [`Self::export_schemas`]
    /// on types transitively reachable from `roots`.
    pub fn reachable_export_default_fns(
        &self,
        roots: impl IntoIterator<Item = TypeId>,
    ) -> BTreeSet<StrId> {
        let mut out = BTreeSet::new();
        if self.export_schemas.is_empty() {
            return out;
        }
        let mut seen = BTreeSet::new();
        let mut work: Vec<TypeId> = roots.into_iter().collect();
        while let Some(ty_id) = work.pop() {
            if !seen.insert(ty_id) {
                continue;
            }
            if let Some(schema) = self.export_schemas.get(&ty_id) {
                for &(_, _, policy) in &schema.fields {
                    if let Some(default_fn) = policy.default_fn() {
                        out.insert(default_fn.link_name);
                    }
                }
            }
            let Some(desc) = self.types.get(ty_id) else {
                continue;
            };
            work.push(desc.js.peeled);
            if let Some(transparent) = desc.js.transparent {
                work.push(transparent.ty);
            }
            match &desc.kind {
                TypeKind::Tuple(elems) => work.extend(elems.iter().copied()),
                TypeKind::Array { element, .. }
                | TypeKind::Slice(element)
                | TypeKind::Reference {
                    pointee: element, ..
                }
                | TypeKind::RawPointer {
                    pointee: element, ..
                }
                | TypeKind::Pattern(element) => work.push(*element),
                TypeKind::Adt { args, kind, .. } => {
                    work.extend(args.iter().copied());
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            work.extend(fields.iter().map(|field| field.ty));
                        }
                        AdtKind::Enum { variants, .. } => {
                            for variant in variants {
                                work.extend(variant.fields.iter().map(|field| field.ty));
                            }
                        }
                        AdtKind::Opaque => {}
                    }
                }
                _ => {}
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{BytesId, InternPool, Interns, SigId, StrId};
    use crate::jir::origin::{SourceFact, SourceFactId};
    use crate::jir::types::{
        JsFacts, LayoutFacts, SigAbi, SigDescriptor, TypeDescriptor, TypeId, TypeKind,
    };

    fn scalar_descriptor(id: u128, kind: TypeKind) -> TypeDescriptor {
        TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind,
            layout: LayoutFacts::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    #[test]
    fn string_membership_holds_for_interned_from_entries_and_decoded_pools() {
        let strings = ["$invoke0", "foo", "$caught"];
        let mut interned = Interns::new();
        for string in strings {
            interned.intern_str(string);
        }
        let from_entries = Interns {
            strings: InternPool::from_entries(strings.map(str::to_owned).to_vec()),
            ..Interns::default()
        };
        assert_eq!(from_entries, interned);
        let encoded = postcard::to_allocvec(&interned).expect("serialize interns");
        let decoded: Interns = postcard::from_bytes(&encoded).expect("deserialize interns");
        let duplicated = Interns {
            strings: InternPool::from_entries(
                ["foo", "foo", "$caught"].map(str::to_owned).to_vec(),
            ),
            ..Interns::default()
        };
        let mut appended = interned.clone();
        appended.intern_str("$exception");
        for table in [&interned, &decoded, &from_entries, &duplicated, &appended] {
            for probe in ["$invoke0", "foo", "$caught", "$exception", "", "$invoke0$1"] {
                assert_eq!(
                    table.contains_str(probe),
                    table.iter_strings().any(|string| string == probe),
                    "{probe:?} in {:?}",
                    table.strings
                );
                assert_eq!(table.str_id(probe).is_some(), table.contains_str(probe));
            }
        }
    }

    #[test]
    fn postcard_roundtrip_automatically_rebuilds_dedup_indices() {
        let mut interns = Interns::new();
        let file = interns.intern_str("src/lib.rs");
        let _sym = interns.intern_str("main$h1");
        let blob = interns.intern_bytes(b"payload");
        interns.intern_type(scalar_descriptor(1, TypeKind::Bool));
        interns.intern_type(scalar_descriptor(2, TypeKind::Char));
        let sig_desc = SigDescriptor {
            inputs: vec![TypeId(1)],
            output: TypeId(2),
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: true,
        };
        let sig = interns.intern_sig(sig_desc.clone());
        let fact_desc = SourceFact {
            file,
            line: 12,
            col: 4,
        };
        let fact = interns.intern_source_fact(fact_desc.clone());

        let encoded = postcard::to_allocvec(&interns).expect("serialize interns");
        let mut decoded: Interns = postcard::from_bytes(&encoded).expect("deserialize interns");
        assert_eq!(decoded, interns);

        // Deserialization automatically rebuilt every lookup index: re-interning deduplicates
        // immediately without any manual rebuild step.
        assert_eq!(decoded.intern_str("src/lib.rs"), file);
        assert_eq!(decoded.intern_bytes(b"payload"), blob);
        assert_eq!(decoded.intern_sig(sig_desc), sig);
        assert_eq!(decoded.intern_source_fact(fact_desc), fact);
        assert_eq!(decoded, interns);

        // Mutating any canonical pool breaks equality, and checkpoint/rollback restores it.
        let mark = decoded.checkpoint();
        let extra = decoded.intern_str("extra");
        assert_ne!(decoded, interns);
        assert_eq!(decoded.str_id("extra"), Some(extra));
        decoded.rollback(mark);
        assert_eq!(decoded, interns);
        assert_eq!(decoded.str_id("extra"), None);
        assert_eq!(decoded.str_id("src/lib.rs"), Some(file));

        let mut diff_bytes = decoded.clone();
        diff_bytes.intern_bytes(&[1, 2, 3]);
        assert_ne!(diff_bytes, interns);

        let mut diff_sigs = decoded.clone();
        diff_sigs.sigs.truncate(0);
        assert_ne!(diff_sigs, interns);

        let mut diff_facts = decoded.clone();
        diff_facts.source_facts.truncate(0);
        assert_ne!(diff_facts, interns);

        let mut diff_types = decoded.clone();
        diff_types.intern_type(scalar_descriptor(3, TypeKind::Never));
        assert_ne!(diff_types, interns);
    }

    #[test]
    fn hash_index_handles_bucket_collisions_without_losing_entries() {
        let mut index = super::HashIndex::default();
        let values = ["alpha", "beta", "gamma"];
        // Force all three entries into the same hash bucket to exercise Bucket::One -> Bucket::Many.
        for (i, _) in values.iter().enumerate() {
            index.insert(42, i as u32);
        }
        for (expected, needle) in values.iter().enumerate() {
            assert_eq!(
                index.find(42, |idx| values[idx as usize] == *needle),
                Some(expected as u32)
            );
        }
        assert_eq!(index.find(42, |idx| values[idx as usize] == "delta"), None);
        assert_eq!(index.find(99, |_| true), None);
    }

    #[test]
    fn from_entries_dedups_strings_bytes_sigs_and_source_facts_keeping_first() {
        let sig = SigDescriptor {
            inputs: vec![TypeId(1)],
            output: TypeId(2),
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: true,
        };
        let fact = SourceFact {
            file: StrId(0),
            line: 7,
            col: 1,
        };
        let mut interns = Interns {
            strings: InternPool::from_entries(vec!["a.rs".to_owned(), "a.rs".to_owned()]),
            bytes: InternPool::from_entries(vec![vec![1, 2], vec![1, 2]]),
            sigs: crate::jir::types::SigTable {
                descriptors: InternPool::from_entries(vec![sig.clone(), sig.clone()]),
            },
            source_facts: InternPool::from_entries(vec![fact.clone(), fact.clone()]),
            ..Interns::default()
        };

        assert_eq!(interns.intern_str("a.rs"), StrId(0));
        assert_eq!(interns.intern_bytes(&[1, 2]), BytesId(0));
        assert_eq!(interns.intern_sig(sig), SigId(0));
        assert_eq!(interns.intern_source_fact(fact), SourceFactId(0));
    }

    #[test]
    fn hash_index_remove_handles_one_and_many_collisions() {
        let mut index = super::HashIndex::default();
        let values = ["alpha", "beta", "gamma"];
        for (i, _) in values.iter().enumerate() {
            index.insert(42, i as u32);
        }
        // Removing a missing index is a no-op.
        index.remove(42, 99);
        index.remove(77, 0);
        assert_eq!(
            index.find(42, |idx| values[idx as usize] == "gamma"),
            Some(2)
        );

        // Remove tail, then head (transitioning Many -> One), then the last entry (emptying bucket).
        index.remove(42, 2);
        assert_eq!(index.find(42, |idx| values[idx as usize] == "gamma"), None);
        assert_eq!(
            index.find(42, |idx| values[idx as usize] == "alpha"),
            Some(0)
        );
        assert_eq!(
            index.find(42, |idx| values[idx as usize] == "beta"),
            Some(1)
        );

        index.remove(42, 0);
        assert_eq!(index.find(42, |idx| values[idx as usize] == "alpha"), None);
        assert_eq!(
            index.find(42, |idx| values[idx as usize] == "beta"),
            Some(1)
        );

        index.remove(42, 1);
        assert_eq!(index.find(42, |_| true), None);
    }

    #[test]
    fn intern_pool_truncate_delta_and_rebuild_match_fresh_pool() {
        let mut pool: InternPool<StrId, String> = InternPool::new();
        for i in 0..24 {
            assert_eq!(pool.intern(format!("sym_{i}")), StrId(i));
        }

        // Small tail truncation (< len / 4): takes O(delta) direct removal path.
        pool.truncate(20);
        let expected_20: InternPool<StrId, String> =
            InternPool::from_entries((0..20).map(|i| format!("sym_{i}")).collect());
        assert_eq!(pool, expected_20);
        for i in 0..20 {
            let s = format!("sym_{i}");
            assert_eq!(pool.find(s.as_str()), Some(StrId(i)));
        }
        for i in 20..24 {
            let s = format!("sym_{i}");
            assert_eq!(pool.find(s.as_str()), None);
        }
        // Re-interning a truncated entry allocates at the new tail and deduplicates afterward.
        assert_eq!(pool.intern_borrowed("sym_22"), StrId(20));
        assert_eq!(pool.intern_borrowed("sym_22"), StrId(20));
        assert_eq!(pool.find("sym_22"), Some(StrId(20)));

        // Large truncation (>= len / 4): takes rebuild_index path.
        pool.truncate(5);
        for i in 0..5 {
            assert_eq!(pool.find(format!("sym_{i}").as_str()), Some(StrId(i)));
        }
        assert_eq!(pool.find("sym_5"), None);
        assert_eq!(pool.find("sym_22"), None);

        // Duplicate entries in `from_entries`: truncating a duplicate tail preserves the earlier id.
        let mut entries: Vec<String> = (0..10).map(|i| format!("k_{i}")).collect();
        entries.push("k_0".to_owned());
        let mut dup_pool: InternPool<StrId, String> = InternPool::from_entries(entries);
        dup_pool.truncate(10); // delta = 1 < 11 / 4 = 2 (direct removal path)
        assert_eq!(dup_pool.find("k_0"), Some(StrId(0)));
        assert_eq!(dup_pool.intern_borrowed("k_0"), StrId(0));
    }

    #[test]
    fn interns_checkpoint_full_and_rollback_full_restore_bit_for_bit() {
        use crate::jir::semantic::DefinitionId;
        use crate::jir::types::{
            AdtKind, AdtMeta, EnumTagLayout, ExportSchema, SpecializedEnumRepr, VariantDescriptor,
        };

        let mut interns = Interns::new();
        for i in 0..12 {
            interns.intern_str(&format!("base_s_{i}"));
        }
        let base_file = interns.intern_str("base.rs");
        let base_blob = interns.intern_bytes(b"base");
        interns.intern_type(scalar_descriptor(1, TypeKind::Bool));
        let base_enum = TypeId(2);
        interns.intern_type(TypeDescriptor {
            id: base_enum,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants: vec![VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 0,
                    }],
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: base_enum,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let base_sig = interns.intern_sig(SigDescriptor {
            inputs: vec![TypeId(1)],
            output: TypeId(1),
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let base_fact = interns.intern_source_fact(SourceFact {
            file: base_file,
            line: 1,
            col: 1,
        });

        let expected = interns.clone();
        let mark = interns.checkpoint_full();

        // Append delta across every table + specialized enum repr + sentinel + export schemas.
        let extra_s = interns.intern_str("extra_sym");
        let _extra_b = interns.intern_bytes(b"extra_blob");
        let _extra_sig = interns.intern_sig(SigDescriptor {
            inputs: vec![TypeId(1), TypeId(2)],
            output: TypeId(1),
            abi: SigAbi::C,
            track_caller: false,
            unwind: true,
        });
        let _extra_fact = interns.intern_source_fact(SourceFact {
            file: extra_s,
            line: 99,
            col: 3,
        });
        let extra_enum = TypeId(99);
        interns.intern_type(scalar_descriptor(99, TypeKind::Char));
        interns.types.set_specialized_enum_repr(
            extra_enum,
            SpecializedEnumRepr::SentinelNiche {
                none_variant: 0,
                some_variant: 1,
                some_field: 0,
            },
        );
        interns.types.set_sentinel_none(Some("$sn".to_owned()));
        let added_schema = ExportSchema {
            variant_names: vec![(0, extra_s)],
            fields: Vec::new(),
        };
        interns.intern_export_schema(base_enum, added_schema);
        assert_ne!(interns, expected);

        interns.rollback_full(mark, &[base_enum]);
        assert_eq!(interns, expected);
        assert_eq!(interns.str_id("extra_sym"), None);
        assert_eq!(interns.str_id("base.rs"), Some(base_file));
        assert_eq!(interns.intern_bytes(b"base"), base_blob);
        assert_eq!(
            interns.intern_sig(SigDescriptor {
                inputs: vec![TypeId(1)],
                output: TypeId(1),
                abi: SigAbi::Rust,
                track_caller: false,
                unwind: false,
            }),
            base_sig
        );
        assert_eq!(
            interns.intern_source_fact(SourceFact {
                file: base_file,
                line: 1,
                col: 1,
            }),
            base_fact
        );
        assert_eq!(interns.ty(extra_enum), None);
        assert_eq!(interns.types.specialized_enum_repr(extra_enum), None);
        assert_eq!(interns.types.sentinel_none(), None);
        assert_eq!(interns.export_schema(base_enum), None);
        interns.types.verify().expect("types verify after rollback");
        interns
            .verify_export_schemas()
            .expect("export schemas verify after rollback");
    }

    #[test]
    fn intern_pool_cow_clone_lazy_index_and_delta_truncate() {
        let mut original: InternPool<StrId, String> = InternPool::new();
        for i in 0..8 {
            assert_eq!(original.intern(format!("base_{i}")), StrId(i));
        }

        // Postcard roundtrip produces a pool with an uninitialized lazy HashIndex.
        let wire = postcard::to_allocvec(&original).expect("serialize InternPool");
        let decoded: InternPool<StrId, String> =
            postcard::from_bytes(&wire).expect("deserialize InternPool");
        assert!(
            decoded.base.index.get().is_none(),
            "deserialized InternPool must not eagerly build HashIndex"
        );
        assert_eq!(decoded.len(), 8);
        assert_eq!(decoded.get_id(StrId(3)).map(String::as_str), Some("base_3"));
        assert_eq!(decoded.iter().count(), 8);
        assert!(
            decoded.base.index.get().is_none(),
            "read-only indexing/iteration must keep HashIndex uninitialized"
        );

        // Cloning shares the same Arc<InternPoolBase> without initializing the index.
        let mut overlay = decoded.clone();
        assert!(std::sync::Arc::ptr_eq(&decoded.base, &overlay.base));
        assert!(decoded.base.index.get().is_none());

        // Interning on a shared clone lazily builds the shared base index and writes new items
        // exclusively into `extra`, leaving `decoded` untouched.
        assert_eq!(overlay.intern_borrowed("base_2"), StrId(2));
        assert!(decoded.base.index.get().is_some());
        assert_eq!(overlay.intern_borrowed("extra_0"), StrId(8));
        assert_eq!(overlay.intern("extra_1".to_owned()), StrId(9));
        assert_eq!(overlay.intern_borrowed("extra_0"), StrId(8));
        assert!(std::sync::Arc::ptr_eq(&decoded.base, &overlay.base));
        assert_eq!(decoded.len(), 8);
        assert_eq!(decoded.find("extra_0"), None);
        assert_eq!(overlay.len(), 10);
        assert_eq!(overlay.extra.len(), 2);
        assert_eq!(overlay.find("extra_1"), Some(StrId(9)));
        assert_eq!(
            overlay.iter_from(7).map(String::as_str).collect::<Vec<_>>(),
            vec!["base_7", "extra_0", "extra_1"]
        );
        assert_eq!(
            overlay.iter_from(9).map(String::as_str).collect::<Vec<_>>(),
            vec!["extra_1"]
        );

        // PartialEq and Serialize ignore the base/extra split.
        let mut flat: InternPool<StrId, String> = InternPool::from_entries(
            (0..8)
                .map(|i| format!("base_{i}"))
                .chain(["extra_0".to_owned(), "extra_1".to_owned()])
                .collect(),
        );
        assert_eq!(overlay, flat);
        assert_eq!(
            postcard::to_allocvec(&overlay).expect("serialize overlay"),
            postcard::to_allocvec(&flat).expect("serialize flat")
        );

        // Delta truncation rolls back `extra` without detaching `base`.
        overlay.truncate(9);
        assert!(std::sync::Arc::ptr_eq(&decoded.base, &overlay.base));
        assert_eq!(overlay.len(), 9);
        assert_eq!(overlay.find("extra_1"), None);
        assert_eq!(overlay.find("extra_0"), Some(StrId(8)));

        overlay.truncate(8);
        assert!(std::sync::Arc::ptr_eq(&decoded.base, &overlay.base));
        assert!(overlay.extra.is_empty());
        assert_eq!(overlay, decoded);
        assert_eq!(overlay.find("extra_0"), None);

        // Truncating into a shared base detaches cleanly without affecting `decoded`.
        overlay.truncate(4);
        assert!(!std::sync::Arc::ptr_eq(&decoded.base, &overlay.base));
        assert_eq!(decoded.len(), 8);
        assert_eq!(overlay.len(), 4);
        assert_eq!(overlay.find("base_3"), Some(StrId(3)));
        assert_eq!(overlay.find("base_4"), None);
        flat.truncate(4);
        assert_eq!(overlay, flat);
    }
}
