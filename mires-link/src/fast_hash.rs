//! Deterministic fixed-key fast hash maps and sets that forbid unordered iteration.
//!
//! [`LookupMap`] and [`LookupSet`] wrap `std::collections::{HashMap, HashSet}` with a fixed-key
//! 64-bit Fx-style hasher ([`FastBuildHasher`]) so hot compiler lookup tables avoid SipHash
//! overhead without depending on per-process randomization or `std`'s `DefaultHasher`.
//!
//! To prevent hash-bucket layout from ever leaking into compiler IR, plans, hashes, or emitted
//! JavaScript, [`LookupMap`] and [`LookupSet`] intentionally omit `.iter()`, `.iter_mut()`,
//! `.keys()`, `.values()`, `.values_mut()`, `.drain()`, and `IntoIterator`. Any traversal must
//! extract a deterministically sorted collection (e.g. [`LookupMap::into_sorted_vec`],
//! [`LookupMap::into_btree_map`], [`LookupSet::into_sorted_vec`], [`LookupSet::into_btree_set`])
//! or use `BTreeMap`/`BTreeSet` directly.

use std::borrow::Borrow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasher, Hash, Hasher};
use std::ops::Index;

const FAST_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

/// Deterministic zero-sized [`BuildHasher`] producing [`FastHasher`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FastBuildHasher;

/// Fixed-key 64-bit Fx-style hasher for ephemeral in-memory compiler lookup tables.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FastHasher(u64);

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher(0)
    }
}

impl FastHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FAST_HASH_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.mix(i as u64);
        self.mix((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i8(&mut self, i: i8) {
        self.mix(u64::from(i.cast_unsigned()));
    }

    #[inline]
    fn write_i16(&mut self, i: i16) {
        self.mix(u64::from(i.cast_unsigned()));
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.mix(u64::from(i.cast_unsigned()));
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i.cast_unsigned());
    }

    #[inline]
    fn write_i128(&mut self, i: i128) {
        let u = i.cast_unsigned();
        self.mix(u as u64);
        self.mix((u >> 64) as u64);
    }

    #[inline]
    fn write_isize(&mut self, i: isize) {
        self.mix(i.cast_unsigned() as u64);
    }
}

/// Fast lookup-only hash map that intentionally omits unordered iteration APIs.
#[derive(Clone, Debug)]
pub(crate) struct LookupMap<K, V>(HashMap<K, V, FastBuildHasher>);

impl<K, V> Default for LookupMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, V: PartialEq> PartialEq for LookupMap<K, V> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<K: Eq + Hash, V: Eq> Eq for LookupMap<K, V> {}

impl<K, V> LookupMap<K, V> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self(HashMap::with_hasher(FastBuildHasher))
    }

    #[inline]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self(HashMap::with_capacity_and_hasher(capacity, FastBuildHasher))
    }

    /// Compatibility constructor matching `HashMap::with_capacity_and_hasher` for callers migrating
    /// from `HashMap<K, V, FastBuildHasher>`.
    #[inline]
    pub(crate) fn with_capacity_and_hasher(capacity: usize, _hasher: FastBuildHasher) -> Self {
        Self::with_capacity(capacity)
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    /// Retains only entries satisfying `keep`. The predicate must be order-independent.
    #[inline]
    pub(crate) fn retain<F>(&mut self, keep: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        self.0.retain(keep);
    }

    /// Retains entries matching `keep` and passes each removed `(K, V)` pair to `on_removed` in
    /// arbitrary hash-bucket order.
    ///
    /// Use ONLY when `on_removed` is order-independent (for example, recording rollback entries
    /// whose sole effect is restoring them into this lookup map).
    #[inline]
    pub(crate) fn retain_with_removed_unordered(
        &mut self,
        mut keep: impl FnMut(&K, &V) -> bool,
        mut on_removed: impl FnMut(K, V),
    ) {
        for (k, v) in self.0.extract_if(|k, v| !keep(k, v)) {
            on_removed(k, v);
        }
    }
}

impl<K: Eq + Hash, V> LookupMap<K, V> {
    #[inline]
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.0.reserve(additional);
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "standard LookupMap capacity API")
    )]
    #[inline]
    pub(crate) fn shrink_to_fit(&mut self) {
        self.0.shrink_to_fit();
    }

    #[inline]
    pub(crate) fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.0.contains_key(key)
    }

    #[inline]
    pub(crate) fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.0.get(key)
    }

    #[inline]
    pub(crate) fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.0.get_mut(key)
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.0.insert(key, value)
    }

    #[inline]
    pub(crate) fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.0.remove(key)
    }

    #[inline]
    pub(crate) fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        self.0.entry(key)
    }

    /// Merges all entries from `other` into `self`, calling `combine(&mut existing, incoming)` on
    /// colliding keys.
    ///
    /// Order-independent because every key in `other` is distinct, so `combine` runs at most once
    /// per key and only updates that key's entry in `self`.
    pub(crate) fn merge_from(&mut self, other: Self, mut combine: impl FnMut(&mut V, V)) {
        for (k, v) in other.0 {
            match self.0.entry(k) {
                Entry::Occupied(mut e) => combine(e.get_mut(), v),
                Entry::Vacant(e) => {
                    e.insert(v);
                }
            }
        }
    }
}

impl<K: Ord, V> LookupMap<K, V> {
    /// Consumes this map and returns all `(K, V)` pairs sorted ascending by key.
    pub(crate) fn into_sorted_vec(self) -> Vec<(K, V)> {
        let mut entries: Vec<(K, V)> = self.0.into_iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        entries
    }

    /// Consumes this map and returns all keys sorted ascending.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "deterministic extraction helper for LookupMap")
    )]
    pub(crate) fn into_sorted_keys(self) -> Vec<K> {
        let mut keys: Vec<K> = self.0.into_keys().collect();
        keys.sort_unstable();
        keys
    }

    /// Returns cloned keys sorted ascending.
    pub(crate) fn sorted_keys(&self) -> Vec<K>
    where
        K: Clone,
    {
        let mut keys: Vec<K> = self.0.keys().cloned().collect();
        keys.sort_unstable();
        keys
    }

    /// Returns borrowed `(&K, &V)` pairs sorted ascending by key.
    pub(crate) fn sorted_entries(&self) -> Vec<(&K, &V)> {
        let mut entries: Vec<(&K, &V)> = self.0.iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        entries
    }

    /// Consumes this map into a deterministic [`BTreeMap`].
    pub(crate) fn into_btree_map(self) -> BTreeMap<K, V> {
        self.0.into_iter().collect()
    }
}

impl<K: Eq + Hash, V> Extend<(K, V)> for LookupMap<K, V> {
    #[inline]
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        self.0.extend(iter);
    }
}

impl<K: Eq + Hash, V> FromIterator<(K, V)> for LookupMap<K, V> {
    #[inline]
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl<K, Q, V> Index<&Q> for LookupMap<K, V>
where
    K: Eq + Hash + Borrow<Q>,
    Q: Eq + Hash + ?Sized,
{
    type Output = V;

    #[inline]
    fn index(&self, key: &Q) -> &Self::Output {
        &self.0[key]
    }
}

/// Fast lookup-only hash set that intentionally omits unordered iteration APIs.
#[derive(Clone, Debug)]
pub(crate) struct LookupSet<K>(HashSet<K, FastBuildHasher>);

impl<K> Default for LookupSet<K> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash> PartialEq for LookupSet<K> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<K: Eq + Hash> Eq for LookupSet<K> {}

impl<K> LookupSet<K> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self(HashSet::with_hasher(FastBuildHasher))
    }

    #[inline]
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self(HashSet::with_capacity_and_hasher(capacity, FastBuildHasher))
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "standard LookupSet mutation API")
    )]
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

impl<K: Eq + Hash> LookupSet<K> {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "standard LookupSet capacity API")
    )]
    #[inline]
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.0.reserve(additional);
    }

    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "standard LookupSet capacity API")
    )]
    #[inline]
    pub(crate) fn shrink_to_fit(&mut self) {
        self.0.shrink_to_fit();
    }

    #[inline]
    pub(crate) fn contains<Q>(&self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.0.contains(value)
    }

    #[inline]
    pub(crate) fn insert(&mut self, value: K) -> bool {
        self.0.insert(value)
    }

    #[inline]
    pub(crate) fn remove<Q>(&mut self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.0.remove(value)
    }

    /// Inserts every element of `other` into `self` (set union; order-independent).
    pub(crate) fn extend_from_set(&mut self, other: Self) {
        if self.0.len() < other.0.len() {
            let old = std::mem::replace(&mut self.0, other.0);
            self.0.extend(old);
        } else {
            self.0.extend(other.0);
        }
    }
}

impl<K: Ord> LookupSet<K> {
    /// Consumes this set and returns all elements sorted ascending.
    pub(crate) fn into_sorted_vec(self) -> Vec<K> {
        let mut items: Vec<K> = self.0.into_iter().collect();
        items.sort_unstable();
        items
    }

    /// Returns cloned elements sorted ascending.
    pub(crate) fn sorted_vec(&self) -> Vec<K>
    where
        K: Clone,
    {
        let mut items: Vec<K> = self.0.iter().cloned().collect();
        items.sort_unstable();
        items
    }

    /// Returns borrowed element references sorted ascending.
    pub(crate) fn sorted_refs(&self) -> Vec<&K> {
        let mut items: Vec<&K> = self.0.iter().collect();
        items.sort_unstable();
        items
    }

    /// Consumes this set into a deterministic [`BTreeSet`].
    pub(crate) fn into_btree_set(self) -> BTreeSet<K> {
        self.0.into_iter().collect()
    }
}

impl<K: Eq + Hash> Extend<K> for LookupSet<K> {
    #[inline]
    fn extend<T: IntoIterator<Item = K>>(&mut self, iter: T) {
        self.0.extend(iter);
    }
}

impl<K: Eq + Hash> FromIterator<K> for LookupSet<K> {
    #[inline]
    fn from_iter<T: IntoIterator<Item = K>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash_val<T: Hash + ?Sized>(v: &T) -> u64 {
        FastBuildHasher.hash_one(v)
    }

    #[test]
    fn fast_hasher_is_deterministic_and_distinguishes_inputs() {
        assert_eq!(hash_val(&"alpha_beta_gamma"), hash_val(&"alpha_beta_gamma"));
        assert_ne!(hash_val(&"alpha"), hash_val(&"beta"));
        assert_ne!(hash_val(&1u32), hash_val(&2u32));
        assert_ne!(hash_val(&1u64), hash_val(&2u64));
        assert_ne!(hash_val(&1u128), hash_val(&(1u128 << 64)));
        assert_ne!(hash_val(&-1i32), hash_val(&1i32));
        assert_ne!(
            hash_val(&b"0123456789abcdef"[..]),
            hash_val(&b"0123456789abcdeg"[..])
        );
    }

    #[test]
    fn lookup_map_basic_ops_and_deterministic_extraction() {
        let mut map = LookupMap::with_capacity(4);
        assert!(map.is_empty());
        assert_eq!(map.insert("cherry", 3), None);
        assert_eq!(map.insert("apple", 1), None);
        assert_eq!(map.insert("banana", 2), None);
        assert_eq!(map.insert("apple", 10), Some(1));
        assert_eq!(map.len(), 3);
        assert!(map.contains_key("banana"));
        assert_eq!(map.get("apple"), Some(&10));
        if let Some(v) = map.get_mut("banana") {
            *v = 20;
        }
        *map.entry("date").or_insert(0) += 40;

        assert_eq!(map.sorted_keys(), vec!["apple", "banana", "cherry", "date"]);
        assert_eq!(
            map.sorted_entries(),
            vec![
                (&"apple", &10),
                (&"banana", &20),
                (&"cherry", &3),
                (&"date", &40)
            ]
        );

        let mut removed = Vec::new();
        map.retain_with_removed_unordered(|_, &v| v >= 10, |k, v| removed.push((k, v)));
        assert_eq!(removed, vec![("cherry", 3)]);
        assert!(!map.contains_key("cherry"));

        let btree = map.clone().into_btree_map();
        assert_eq!(
            btree.into_iter().collect::<Vec<_>>(),
            vec![("apple", 10), ("banana", 20), ("date", 40)]
        );
        assert_eq!(
            map.clone().into_sorted_vec(),
            vec![("apple", 10), ("banana", 20), ("date", 40)]
        );
        assert_eq!(
            map.clone().into_sorted_keys(),
            vec!["apple", "banana", "date"]
        );

        assert_eq!(map.remove("banana"), Some(20));
        map.retain(|k, _| *k != "date");
        assert_eq!(map.into_sorted_vec(), vec![("apple", 10)]);
    }

    #[test]
    fn lookup_map_extend_clear_and_compat_ctor() {
        let mut map = LookupMap::with_capacity_and_hasher(2, FastBuildHasher);
        map.reserve(4);
        map.extend([(3u32, "c"), (1u32, "a"), (2u32, "b")]);
        assert_eq!(map.sorted_keys(), vec![1, 2, 3]);
        map.shrink_to_fit();
        map.clear();
        assert!(map.is_empty());
    }

    #[test]
    fn lookup_set_basic_ops_and_deterministic_extraction() {
        let mut set: LookupSet<u32> = [30, 10, 20, 10].into_iter().collect();
        assert_eq!(set.len(), 3);
        assert!(set.contains(&20));
        assert!(!set.insert(20));
        assert!(set.insert(5));
        assert_eq!(set.sorted_vec(), vec![5, 10, 20, 30]);
        assert_eq!(set.sorted_refs(), vec![&5, &10, &20, &30]);
        assert_eq!(
            set.clone().into_btree_set(),
            BTreeSet::from([5, 10, 20, 30])
        );
        assert!(set.remove(&10));
        assert_eq!(set.clone().into_sorted_vec(), vec![5, 20, 30]);
        set.reserve(8);
        set.shrink_to_fit();
        set.clear();
        assert!(set.is_empty());
    }
}
