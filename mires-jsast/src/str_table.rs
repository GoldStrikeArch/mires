//! Deterministic fixed-key open-addressed string tables shared across `mires-jsast`.
//!
//! `HashMap`/`HashSet`/`DefaultHasher` are banned in `mires-jsast` so AST passes, minification,
//! and SROA remain canonical across runs and platforms. All tables here preserve deterministic
//! ordering (insertion order for dynamic tables, strict lexicographical order for
//! [`SortedStrIndex`]), scan linearly with zero extra heap allocation up to
//! [`SMALL_LINEAR_LIMIT`] entries, and promote to a flat power-of-two `Option<NonZeroU32>` slot
//! table above that threshold.

use std::num::NonZeroU32;

/// Maximum number of entries scanned linearly before allocating an open-addressed slot table.
pub(crate) const SMALL_LINEAR_LIMIT: usize = 8;

/// Fast deterministic fixed-key 64-bit string hash (zero `unsafe`, 8 bytes per multiply).
#[inline]
pub(crate) fn fast_str_hash(s: &str) -> u64 {
    let bytes = s.as_bytes();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let word = u64::from_le_bytes(chunk);
        h = (h ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

#[inline]
fn encode_slot(idx: usize) -> NonZeroU32 {
    u32::try_from(idx)
        .ok()
        .and_then(|n| n.checked_add(1))
        .and_then(NonZeroU32::new)
        .expect("string table exceeded u32::MAX - 1 entries")
}

#[inline]
fn decode_slot(slot: NonZeroU32) -> usize {
    (slot.get() - 1) as usize
}

/// Flat power-of-two open-addressed index table mapping 64-bit hashes to 0-based entry indices.
///
/// Empty while the owning table holds at most [`SMALL_LINEAR_LIMIT`] entries. Uses
/// `Option<NonZeroU32>` so empty slots need no sentinel value while keeping 4 bytes per slot.
#[derive(Clone, Debug, Default)]
struct SlotTable {
    slots: Vec<Option<NonZeroU32>>,
}

impl SlotTable {
    fn with_capacity_for(count: usize) -> Self {
        if count <= SMALL_LINEAR_LIMIT {
            return Self::default();
        }
        let cap = (count * 2).next_power_of_two().max(32);
        Self {
            slots: vec![None; cap],
        }
    }

    fn from_hashes(count: usize, hashes: impl Iterator<Item = u64>) -> Self {
        let mut table = Self::with_capacity_for(count);
        if !table.is_empty() {
            let mask = table.slots.len() - 1;
            for (idx, hash) in hashes.enumerate() {
                let slot = encode_slot(idx);
                let mut pos = (hash as usize) & mask;
                while table.slots[pos].is_some() {
                    pos = (pos + 1) & mask;
                }
                table.slots[pos] = Some(slot);
            }
        }
        table
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.slots.len()
    }

    fn rebuild(&mut self, new_len: usize, hashes: impl Iterator<Item = u64>) {
        debug_assert!(new_len.is_power_of_two());
        let mask = new_len - 1;
        let mut slots = vec![None; new_len];
        for (idx, hash) in hashes.enumerate() {
            let slot = encode_slot(idx);
            let mut pos = (hash as usize) & mask;
            while slots[pos].is_some() {
                pos = (pos + 1) & mask;
            }
            slots[pos] = Some(slot);
        }
        self.slots = slots;
    }

    #[inline]
    fn find(&self, hash: u64, mut eq: impl FnMut(usize) -> bool) -> Option<usize> {
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let idx = decode_slot(self.slots[pos]?);
            if eq(idx) {
                return Some(idx);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn find_or_vacant(&self, hash: u64, mut eq: impl FnMut(usize) -> bool) -> Result<usize, usize> {
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            match self.slots[pos] {
                None => return Err(pos),
                Some(slot) => {
                    let idx = decode_slot(slot);
                    if eq(idx) {
                        return Ok(idx);
                    }
                }
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn insert_at(&mut self, pos: usize, entry_idx: usize) {
        self.slots[pos] = Some(encode_slot(entry_idx));
    }

    #[inline]
    fn insert_unique(&mut self, hash: u64, entry_idx: usize) {
        let mask = self.slots.len() - 1;
        let mut pos = (hash as usize) & mask;
        while self.slots[pos].is_some() {
            pos = (pos + 1) & mask;
        }
        self.slots[pos] = Some(encode_slot(entry_idx));
    }
}

/// One entry stored inside [`StrTable`].
#[derive(Clone, Debug)]
pub(crate) struct StrEntry<'a, V> {
    pub(crate) key: &'a str,
    pub(crate) hash: u64,
    pub(crate) value: V,
}

/// Deterministic growable borrowed `&'a str -> V` table preserving insertion order.
///
/// Equality (`PartialEq`/`Eq`) is order-independent (entry set equality).
#[derive(Clone, Debug)]
pub(crate) struct StrTable<'a, V> {
    entries: Vec<StrEntry<'a, V>>,
    slots: SlotTable,
}

impl<V> Default for StrTable<'_, V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            slots: SlotTable::default(),
        }
    }
}

impl<'a, V> StrTable<'a, V> {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(crate) fn entries(&self) -> &[StrEntry<'a, V>] {
        &self.entries
    }

    #[inline]
    pub(crate) fn entry_mut(&mut self, idx: usize) -> &mut StrEntry<'a, V> {
        &mut self.entries[idx]
    }

    #[inline]
    pub(crate) fn get(&self, key: &str) -> Option<&V> {
        if self.entries.is_empty() {
            return None;
        }
        self.get_with_hash(key, fast_str_hash(key))
    }

    #[inline]
    pub(crate) fn get_with_hash(&self, key: &str, hash: u64) -> Option<&V> {
        if self.entries.is_empty() {
            return None;
        }
        if self.slots.is_empty() {
            return self
                .entries
                .iter()
                .find(|entry| entry.hash == hash && entry.key == key)
                .map(|entry| &entry.value);
        }
        self.slots
            .find(hash, |idx| {
                let entry = &self.entries[idx];
                entry.hash == hash && entry.key == key
            })
            .map(|idx| &self.entries[idx].value)
    }

    /// Returns the dense entry index for `key`, inserting `make()` when absent.
    #[inline]
    pub(crate) fn get_or_insert_with(&mut self, key: &'a str, make: impl FnOnce() -> V) -> usize {
        let hash = fast_str_hash(key);
        if self.slots.is_empty() {
            for (idx, entry) in self.entries.iter().enumerate() {
                if entry.hash == hash && entry.key == key {
                    return idx;
                }
            }
            let idx = self.entries.len();
            self.entries.push(StrEntry {
                key,
                hash,
                value: make(),
            });
            if self.entries.len() > SMALL_LINEAR_LIMIT {
                self.rebuild_slots(32);
            }
            return idx;
        }
        if (self.entries.len() + 1) * 2 > self.slots.capacity() {
            self.rebuild_slots(self.slots.capacity() * 2);
        }
        match self.slots.find_or_vacant(hash, |idx| {
            let entry = &self.entries[idx];
            entry.hash == hash && entry.key == key
        }) {
            Ok(idx) => idx,
            Err(pos) => {
                let idx = self.entries.len();
                self.entries.push(StrEntry {
                    key,
                    hash,
                    value: make(),
                });
                self.slots.insert_at(pos, idx);
                idx
            }
        }
    }

    /// Inserts `(key, value)` if absent, or combines `value` into the existing entry via `combine`.
    #[inline]
    pub(crate) fn upsert_with_hash(
        &mut self,
        key: &'a str,
        hash: u64,
        value: V,
        combine: impl FnOnce(&mut V, V),
    ) {
        if self.slots.is_empty() {
            for entry in &mut self.entries {
                if entry.hash == hash && entry.key == key {
                    combine(&mut entry.value, value);
                    return;
                }
            }
            self.entries.push(StrEntry { key, hash, value });
            if self.entries.len() > SMALL_LINEAR_LIMIT {
                self.rebuild_slots(32);
            }
            return;
        }
        if (self.entries.len() + 1) * 2 > self.slots.capacity() {
            self.rebuild_slots(self.slots.capacity() * 2);
        }
        match self.slots.find_or_vacant(hash, |idx| {
            let entry = &self.entries[idx];
            entry.hash == hash && entry.key == key
        }) {
            Ok(idx) => combine(&mut self.entries[idx].value, value),
            Err(pos) => {
                let idx = self.entries.len();
                self.entries.push(StrEntry { key, hash, value });
                self.slots.insert_at(pos, idx);
            }
        }
    }

    pub(crate) fn merge_with(&mut self, mut other: Self, mut combine: impl FnMut(&mut V, V)) {
        if self.entries.len() < other.entries.len() {
            std::mem::swap(self, &mut other);
        }
        if other.entries.is_empty() {
            return;
        }
        let total = self.entries.len() + other.entries.len();
        let needed = total * 2;
        if needed > self.slots.capacity() && total > SMALL_LINEAR_LIMIT {
            self.rebuild_slots(needed.next_power_of_two().max(32));
        }
        for entry in other.entries {
            self.upsert_with_hash(entry.key, entry.hash, entry.value, |existing, incoming| {
                combine(existing, incoming);
            });
        }
    }

    fn rebuild_slots(&mut self, new_len: usize) {
        self.slots
            .rebuild(new_len, self.entries.iter().map(|entry| entry.hash));
    }
}

impl<V: PartialEq> PartialEq for StrTable<'_, V> {
    fn eq(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len()
            && self
                .entries
                .iter()
                .all(|entry| other.get_with_hash(entry.key, entry.hash) == Some(&entry.value))
    }
}

impl<V: Eq> Eq for StrTable<'_, V> {}

/// Deterministic fixed-key open-addressed borrowed string set.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct StrSet<'a> {
    inner: StrTable<'a, ()>,
}

impl<'a> StrSet<'a> {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[inline]
    pub(crate) fn contains(&self, key: &str) -> bool {
        self.inner.get(key).is_some()
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: &'a str) {
        self.insert_with_hash(key, fast_str_hash(key));
    }

    #[inline]
    pub(crate) fn insert_with_hash(&mut self, key: &'a str, hash: u64) {
        self.inner.upsert_with_hash(key, hash, (), |(), ()| {});
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.inner.merge_with(other.inner, |(), ()| {});
    }

    pub(crate) fn iter_hashed(&self) -> impl Iterator<Item = (&'a str, u64)> + '_ {
        self.inner.entries().iter().map(|e| (e.key, e.hash))
    }
}

/// Deterministic fixed-key open-addressed borrowed string frequency table.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct StrCountTable<'a> {
    inner: StrTable<'a, usize>,
}

impl<'a> StrCountTable<'a> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    pub(crate) fn get(&self, key: &str) -> Option<usize> {
        self.inner.get(key).copied()
    }

    #[inline]
    pub(crate) fn get_with_hash(&self, key: &str, hash: u64) -> Option<usize> {
        self.inner.get_with_hash(key, hash).copied()
    }

    #[inline]
    pub(crate) fn add(&mut self, key: &'a str, delta: usize) {
        self.inner
            .upsert_with_hash(key, fast_str_hash(key), delta, |count, d| *count += d);
    }

    pub(crate) fn merge(&mut self, other: Self) {
        self.inner
            .merge_with(other.inner, |count, incoming| *count += incoming);
    }
}

/// Deterministic O(1) borrowed `&str -> u32` table backed by a sorted `Vec<&'a str>`.
///
/// Indices `0..len()` are in strict lexicographical order (matching `BTreeMap`/`BTreeSet`
/// iteration order). Small tables (`<= SMALL_LINEAR_LIMIT`) scan linearly with zero extra heap
/// allocation; larger tables build one flat open-addressed lookup table.
pub(crate) struct SortedStrIndex<'a> {
    names: Vec<&'a str>,
    slots: SlotTable,
}

impl<'a> SortedStrIndex<'a> {
    pub(crate) fn from_unsorted(mut names: Vec<&'a str>) -> Self {
        names.sort_unstable();
        names.dedup();
        Self::from_sorted_deduped(names)
    }

    pub(crate) fn from_sorted_deduped(names: Vec<&'a str>) -> Self {
        let slots = SlotTable::from_hashes(names.len(), names.iter().map(|&n| fast_str_hash(n)));
        Self { names, slots }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.names.len()
    }

    #[inline]
    pub(crate) fn name(&self, id: u32) -> &'a str {
        self.names[id as usize]
    }

    #[inline]
    pub(crate) fn names(&self) -> &[&'a str] {
        &self.names
    }

    #[inline]
    pub(crate) fn contains(&self, s: &str) -> bool {
        self.get(s).is_some()
    }

    #[inline]
    pub(crate) fn get(&self, s: &str) -> Option<u32> {
        if self.slots.is_empty() {
            for (i, &name) in self.names.iter().enumerate() {
                if name == s {
                    return Some(i as u32);
                }
            }
            return None;
        }
        let hash = fast_str_hash(s);
        self.slots
            .find(hash, |idx| self.names[idx] == s)
            .map(|idx| idx as u32)
    }
}

/// Deterministic O(1) owned `String -> V` lookup map for AST rewrite passes.
///
/// Small maps (`<= SMALL_LINEAR_LIMIT`) scan linearly; larger maps use one flat open-addressed
/// index table so AST rewriting avoids `BTreeMap` pointer chasing on every identifier.
pub(crate) struct OwnedStrMap<V> {
    entries: Vec<(String, V)>,
    slots: SlotTable,
}

impl<V> OwnedStrMap<V> {
    pub(crate) fn from_entries(entries: Vec<(String, V)>) -> Self {
        let slots = SlotTable::from_hashes(
            entries.len(),
            entries.iter().map(|(k, _)| fast_str_hash(k.as_str())),
        );
        Self { entries, slots }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(crate) fn get(&self, key: &str) -> Option<&V> {
        if self.slots.is_empty() {
            for (k, v) in &self.entries {
                if k == key {
                    return Some(v);
                }
            }
            return None;
        }
        let hash = fast_str_hash(key);
        self.slots
            .find(hash, |idx| self.entries[idx].0 == key)
            .map(|idx| &self.entries[idx].1)
    }

    #[inline]
    pub(crate) fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
}

struct ArenaEntry<V> {
    key_start: u32,
    key_len: u32,
    hash: u64,
    value: V,
}

/// Compact owned string map storing all unique keys contiguously in one `String` arena.
///
/// Tracks `[min_key_len, max_key_len]` so lookups for out-of-range lengths return `None` before
/// hashing.
pub(crate) struct ArenaStrMap<V> {
    keys: String,
    entries: Vec<ArenaEntry<V>>,
    slots: SlotTable,
    min_key_len: usize,
    max_key_len: usize,
}

impl<V> Default for ArenaStrMap<V> {
    fn default() -> Self {
        Self {
            keys: String::new(),
            entries: Vec::new(),
            slots: SlotTable::default(),
            min_key_len: usize::MAX,
            max_key_len: 0,
        }
    }
}

impl<V> ArenaStrMap<V> {
    pub(crate) fn with_capacity(count: usize) -> Self {
        if count == 0 {
            return Self::default();
        }
        Self {
            keys: String::with_capacity(count.saturating_mul(6)),
            entries: Vec::with_capacity(count),
            slots: SlotTable::with_capacity_for(count),
            min_key_len: usize::MAX,
            max_key_len: 0,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts a key not already present in the map.
    pub(crate) fn insert_unique(&mut self, key: &str, value: V) {
        debug_assert!(
            self.get(key).is_none(),
            "duplicate key `{key}` inserted into ArenaStrMap"
        );
        let key_len = key.len();
        let key_start = u32::try_from(self.keys.len()).expect("arena key buffer exceeded u32::MAX");
        self.keys.push_str(key);
        let hash = fast_str_hash(key);
        let idx = self.entries.len();
        self.entries.push(ArenaEntry {
            key_start,
            key_len: u32::try_from(key_len).expect("arena key length exceeded u32::MAX"),
            hash,
            value,
        });
        if key_len < self.min_key_len {
            self.min_key_len = key_len;
        }
        if key_len > self.max_key_len {
            self.max_key_len = key_len;
        }
        if self.slots.is_empty() {
            if self.entries.len() > SMALL_LINEAR_LIMIT {
                self.rebuild_slots(32);
            }
            return;
        }
        if self.entries.len() * 2 > self.slots.capacity() {
            self.rebuild_slots(self.slots.capacity() * 2);
            return;
        }
        self.slots.insert_unique(hash, idx);
    }

    #[inline]
    pub(crate) fn get(&self, key: &str) -> Option<&V> {
        let len = key.len();
        if self.entries.is_empty() || len < self.min_key_len || len > self.max_key_len {
            return None;
        }
        let hash = fast_str_hash(key);
        let len32 = len as u32;
        if self.slots.is_empty() {
            for entry in &self.entries {
                if entry.hash == hash && entry.key_len == len32 {
                    let start = entry.key_start as usize;
                    if &self.keys[start..start + len] == key {
                        return Some(&entry.value);
                    }
                }
            }
            return None;
        }
        self.slots
            .find(hash, |idx| {
                let entry = &self.entries[idx];
                if entry.hash != hash || entry.key_len != len32 {
                    return false;
                }
                let start = entry.key_start as usize;
                &self.keys[start..start + len] == key
            })
            .map(|idx| &self.entries[idx].value)
    }

    fn rebuild_slots(&mut self, new_len: usize) {
        self.slots
            .rebuild(new_len, self.entries.iter().map(|entry| entry.hash));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn str_table_promotes_linear_to_hashed_and_preserves_insertion_order() {
        let keys: Vec<String> = (0..40).map(|i| format!("ident_{i:02}")).collect();
        let mut table = StrTable::<usize>::default();
        assert!(table.is_empty());

        for (i, key) in keys.iter().enumerate() {
            let idx = table.get_or_insert_with(key.as_str(), || i * 10);
            assert_eq!(idx, i);
        }
        assert_eq!(table.len(), 40);
        for (i, key) in keys.iter().enumerate() {
            assert_eq!(table.get(key.as_str()), Some(&(i * 10)));
            assert_eq!(table.get_or_insert_with(key.as_str(), || 999), i);
        }
        assert_eq!(table.get("missing"), None);
        let ordered: Vec<&str> = table.entries().iter().map(|e| e.key).collect();
        assert_eq!(ordered, keys.iter().map(String::as_str).collect::<Vec<_>>());
    }

    #[test]
    fn str_set_and_count_table_merge_and_eq_are_order_independent() {
        let keys: Vec<String> = (0..30).map(|i| format!("sym_{i:02}")).collect();
        let mut set_a = StrSet::default();
        let mut set_b = StrSet::default();
        let mut counts_a = StrCountTable::default();
        let mut counts_b = StrCountTable::default();

        for key in &keys[..20] {
            set_a.insert(key.as_str());
            counts_a.add(key.as_str(), 2);
        }
        for key in &keys[10..] {
            set_b.insert(key.as_str());
            counts_b.add(key.as_str(), 3);
        }

        let mut merged_set_ab = set_a.clone();
        merged_set_ab.merge(set_b.clone());
        let mut merged_set_ba = set_b;
        merged_set_ba.merge(set_a);
        assert_eq!(merged_set_ab, merged_set_ba);
        for key in &keys {
            assert!(merged_set_ab.contains(key.as_str()));
        }
        assert!(!merged_set_ab.contains("absent"));

        let mut merged_counts_ab = counts_a.clone();
        merged_counts_ab.merge(counts_b.clone());
        let mut merged_counts_ba = counts_b;
        merged_counts_ba.merge(counts_a);
        assert_eq!(merged_counts_ab, merged_counts_ba);
        assert_eq!(merged_counts_ab.len(), 30);
        assert_eq!(merged_counts_ab.get("sym_00"), Some(2));
        assert_eq!(merged_counts_ab.get("sym_15"), Some(5));
        assert_eq!(merged_counts_ab.get("sym_29"), Some(3));
    }

    #[test]
    fn sorted_index_and_owned_map_work_across_linear_and_hashed_sizes() {
        for count in [0usize, 1, 8, 9, 50] {
            let owned: Vec<String> = (0..count).map(|i| format!("v_{i:03}")).collect();
            let mut raw: Vec<&str> = owned.iter().rev().map(String::as_str).collect();
            if count > 0 {
                raw.push(owned[0].as_str());
            }
            let index = SortedStrIndex::from_unsorted(raw);
            assert_eq!(index.len(), count);
            for (i, name) in owned.iter().enumerate() {
                assert_eq!(index.name(i as u32), name.as_str());
                assert_eq!(index.get(name.as_str()), Some(i as u32));
                assert!(index.contains(name.as_str()));
            }
            assert_eq!(index.get("nope"), None);

            let entries: Vec<(String, usize)> = owned
                .iter()
                .enumerate()
                .map(|(i, k)| (k.clone(), i + 1))
                .collect();
            let map = OwnedStrMap::from_entries(entries);
            assert_eq!(map.is_empty(), count == 0);
            for (i, name) in owned.iter().enumerate() {
                assert_eq!(map.get(name.as_str()), Some(&(i + 1)));
                assert!(map.contains_key(name.as_str()));
            }
            assert_eq!(map.get("nope"), None);
        }
    }

    #[test]
    fn arena_str_map_tracks_length_bounds_and_grows() {
        for count in [0usize, 3, 8, 9, 64] {
            let mut map = ArenaStrMap::with_capacity(count);
            for i in 0..count {
                map.insert_unique(&format!("local_{i:02}"), i);
            }
            assert_eq!(map.is_empty(), count == 0);
            for i in 0..count {
                assert_eq!(map.get(&format!("local_{i:02}")), Some(&i));
            }
            assert_eq!(map.get("a"), None);
            assert_eq!(map.get("very_long_nonexistent_identifier_name"), None);
        }
    }
}
