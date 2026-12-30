//! [`HashMap`], and iterating one.

use alloc::vec::Vec;
use core::cell::Cell;
use core::fmt;
use core::iter::{ExactSizeIterator, FusedIterator};
use core::marker::PhantomData;

use super::key::MapKey;
use super::raw::{self, RawMap};

/// Non-transparent storage cell inside the host `Map` so `&MapEntry<V>` / `&mut MapEntry<V>`
/// always stay indirect (`PointerForm::Thin`) even when `Option<V>` uses null-niche lowering.
///
/// Wraps `Option<V>` in [`Cell`] so [`HashMap::clear`] and [`Drop`] can take and drop every
/// stored value through the shared entry slice returned by [`raw::map_values`].
struct MapEntry<V> {
    value: Cell<Option<V>>,
}

/// Takes and drops every stored value in `vals`, using a drop guard so remaining entries are still
/// dropped if a destructor unwinds.
///
/// Uses an explicit index instead of `slice::split_first` to avoid allocating a fresh fat-slice
/// descriptor on every iteration, and forgets the guard on the normal non-unwinding path.
fn drop_entry_slice<V>(vals: &[&MapEntry<V>]) {
    struct DropGuard<'a, V> {
        vals: &'a [&'a MapEntry<V>],
        index: usize,
    }

    impl<V> Drop for DropGuard<'_, V> {
        fn drop(&mut self) {
            let len = self.vals.len();
            while self.index < len {
                let i = self.index;
                self.index = i + 1;
                drop(self.vals[i].value.take());
            }
        }
    }

    let mut guard = DropGuard { vals, index: 0 };
    let len = vals.len();
    while guard.index < len {
        let i = guard.index;
        guard.index = i + 1;
        drop(guard.vals[i].value.take());
    }
    core::mem::forget(guard);
}

/// A hash map that is a host `Map`.
///
/// `repr(transparent)`, so the value the backend keeps in a local of this type is the `Map` object
/// and nothing wraps it: a map moved into a struct, captured by a closure or returned from a
/// function is still the same host object. Dropping the map (or calling [`clear`](Self::clear))
/// drops all stored `V` values when `V` needs drop, while the host `Map` itself is reclaimed by
/// the engine's garbage collector.
///
/// Lookup takes anything of the key's own [class](MapKey::Class), so a `HashMap<String, V>` is read
/// with a `&str`.
#[repr(transparent)]
pub struct HashMap<K, V> {
    raw: RawMap,
    marker: PhantomData<(K, V)>,
}

impl<K, V> HashMap<K, V> {
    /// Takes and drops every stored `V` value (when `V` needs drop) without clearing the map.
    // Prevents rustc MIR inlining from tearing open `self.raw`/`MapEntry` before `mires-link`
    // native `HostHashMap` lowering; `mires-link`'s own inliner inlines the lowered JS Map ops.
    #[inline(never)]
    fn drop_values_only(&mut self) {
        if core::mem::needs_drop::<V>() && raw::map_len(self.raw) != 0 {
            #[expect(
                unsafe_code,
                reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
            )]
            // SAFETY: Every value in `self.raw` is a `MapEntry<V>`, and `&mut self` guarantees
            // exclusive access with no other live references to entries.
            let vals = unsafe { raw::map_values::<MapEntry<V>>(self.raw) };
            drop_entry_slice(vals);
        }
    }

    /// Takes and drops every stored `V` value (when `V` needs drop) and clears the underlying
    /// host `Map`, using a drop guard so the map is still cleared if a destructor unwinds.
    #[inline(never)]
    fn clear_entries(&mut self) {
        if core::mem::needs_drop::<V>() {
            if raw::map_len(self.raw) == 0 {
                return;
            }

            struct ClearGuard {
                raw: RawMap,
            }

            impl Drop for ClearGuard {
                fn drop(&mut self) {
                    raw::map_clear(self.raw);
                }
            }

            let _clear = ClearGuard { raw: self.raw };
            #[expect(
                unsafe_code,
                reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
            )]
            // SAFETY: Every value in `self.raw` is a `MapEntry<V>`, `&mut self` guarantees
            // exclusive access with no other live references to entries, and `_clear` drops after
            // `drop_entry_slice` returns or unwinds so `self.raw` is only cleared once `vals` is
            // no longer live.
            let vals = unsafe { raw::map_values::<MapEntry<V>>(self.raw) };
            drop_entry_slice(vals);
        } else {
            raw::map_clear(self.raw);
        }
    }
}

impl<K, V> Drop for HashMap<K, V> {
    fn drop(&mut self) {
        self.drop_values_only();
    }
}

impl<K: MapKey, V> HashMap<K, V> {
    /// An empty map.
    #[inline(never)]
    #[must_use]
    pub fn new() -> HashMap<K, V> {
        HashMap {
            raw: raw::map_new(),
            marker: PhantomData,
        }
    }

    /// How many entries the map holds.
    #[inline(never)]
    #[must_use]
    pub fn len(&self) -> usize {
        raw::map_len(self.raw)
    }

    /// Whether the map holds nothing.
    #[inline(never)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Removes every entry, dropping all stored values.
    #[inline(never)]
    pub fn clear(&mut self) {
        self.clear_entries();
    }

    /// Inserts a value, returning the one the key held before.
    #[inline(never)]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let class = key.as_class();
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every entry in `self.raw` is a `MapEntry<V>`, and `&mut self` grants exclusive
        // access for the duration of this borrow.
        let existing = unsafe { raw::map_try_get_mut::<K::Class, MapEntry<V>>(self.raw, class) };
        if let Some(held) = existing {
            return held.value.get_mut().replace(value);
        }
        raw::map_set(
            self.raw,
            class,
            MapEntry {
                value: Cell::new(Some(value)),
            },
        );
        None
    }

    /// The value a key holds.
    #[inline(never)]
    #[must_use]
    pub fn get(&self, key: &K::Class) -> Option<&V> {
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every entry in `self.raw` is a `MapEntry<V>`, and `&self` prevents concurrent
        // mutation for the returned lifetime.
        let held: &MapEntry<V> = unsafe { raw::map_try_get(self.raw, key) }?;
        #[expect(
            unsafe_code,
            reason = "reads MapEntry Cell under shared &self borrow; invariant documented below"
        )]
        // SAFETY: `&self` prevents concurrent mutation of `MapEntry::value` (which is only
        // mutated when `&mut self` is held) for the returned lifetime.
        unsafe {
            (*held.value.as_ptr()).as_ref()
        }
    }

    /// The value a key holds, to write through.
    ///
    /// The reference names the place inside the host `Map`, so a write through it is what the next
    /// [`get`](HashMap::get) reads.
    #[inline(never)]
    #[must_use]
    pub fn get_mut(&mut self, key: &K::Class) -> Option<&mut V> {
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every entry in `self.raw` is a `MapEntry<V>`, and `&mut self` guarantees unique
        // access for the returned lifetime.
        let held: &mut MapEntry<V> = unsafe { raw::map_try_get_mut(self.raw, key) }?;
        held.value.get_mut().as_mut()
    }

    /// Removes a key, returning the value it held.
    #[inline(never)]
    pub fn remove(&mut self, key: &K::Class) -> Option<V> {
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every entry in `self.raw` is a `MapEntry<V>`, `&mut self` guarantees exclusive
        // access, and `held` is not used after `raw::map_del`.
        let held: &mut MapEntry<V> = unsafe { raw::map_try_get_mut(self.raw, key) }?;
        let taken = held.value.get_mut().take();
        let _ = raw::map_del(self.raw, key);
        taken
    }

    /// Whether a key is in the map.
    #[inline(never)]
    #[must_use]
    pub fn contains_key(&self, key: &K::Class) -> bool {
        raw::map_has(self.raw, key)
    }

    /// Every entry, in the host's insertion order.
    ///
    /// Keys and stored entry references are snapshotted in matching insertion order so iteration
    /// performs zero per-entry `Map` lookups. The map cannot change while the iterator is alive.
    #[inline(never)]
    #[must_use]
    pub fn iter(&self) -> Iter<'_, K, V> {
        if raw::map_len(self.raw) == 0 {
            return Iter {
                keys: &[],
                vals: &[],
                index: 0,
                marker: PhantomData,
            };
        }
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every key in `self.raw` snapshots as `K::Snapshot`, and the returned slice
        // borrows from `&self`.
        let keys = unsafe { raw::map_keys::<K::Snapshot>(self.raw) };
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every value in `self.raw` is a `MapEntry<V>`, and `&self` prevents mutation
        // while `Iter` is alive.
        let vals = unsafe { raw::map_values::<MapEntry<V>>(self.raw) };
        Iter {
            keys,
            vals,
            index: 0,
            marker: PhantomData,
        }
    }

    /// Every entry with mutable access to each value, in the host's insertion order.
    #[inline(never)]
    #[must_use]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        if raw::map_len(self.raw) == 0 {
            return IterMut {
                keys: &[],
                vals: &[],
                index: 0,
                marker: PhantomData,
            };
        }
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every key in `self.raw` snapshots as `K::Snapshot`, and the returned slice
        // borrows from `&mut self`.
        let keys = unsafe { raw::map_keys::<K::Snapshot>(self.raw) };
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every value in `self.raw` is a distinct `MapEntry<V>`, and `&mut self` grants
        // exclusive access to all entries for the lifetime of `IterMut`.
        let vals = unsafe { raw::map_values::<MapEntry<V>>(self.raw) };
        IterMut {
            keys,
            vals,
            index: 0,
            marker: PhantomData,
        }
    }

    /// Every key in the map, in the host's insertion order.
    #[inline(never)]
    #[must_use]
    pub fn keys(&self) -> Keys<'_, K, V> {
        if raw::map_len(self.raw) == 0 {
            return Keys {
                keys: &[],
                index: 0,
                marker: PhantomData,
            };
        }
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every key in `self.raw` snapshots as `K::Snapshot`, and the returned slice
        // borrows from `&self`.
        let keys = unsafe { raw::map_keys::<K::Snapshot>(self.raw) };
        Keys {
            keys,
            index: 0,
            marker: PhantomData,
        }
    }

    /// Every value in the map, in the host's insertion order.
    #[inline(never)]
    #[must_use]
    pub fn values(&self) -> Values<'_, K, V> {
        if raw::map_len(self.raw) == 0 {
            return Values {
                vals: &[],
                index: 0,
                marker: PhantomData,
            };
        }
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every value in `self.raw` is a `MapEntry<V>`, and `&self` prevents mutation
        // while `Values` is alive.
        let vals = unsafe { raw::map_values::<MapEntry<V>>(self.raw) };
        Values {
            vals,
            index: 0,
            marker: PhantomData,
        }
    }

    /// Mutable access to every value in the map, in the host's insertion order.
    #[inline(never)]
    #[must_use]
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
        if raw::map_len(self.raw) == 0 {
            return ValuesMut {
                vals: &[],
                index: 0,
                marker: PhantomData,
            };
        }
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every value in `self.raw` is a distinct `MapEntry<V>`, and `&mut self` grants
        // exclusive access to all entries for the lifetime of `ValuesMut`.
        let vals = unsafe { raw::map_values::<MapEntry<V>>(self.raw) };
        ValuesMut {
            vals,
            index: 0,
            marker: PhantomData,
        }
    }

    /// Gets the given key's corresponding entry in the map for in-place manipulation.
    #[inline(never)]
    #[must_use]
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        if self.contains_key(key.as_class()) {
            Entry::Occupied(OccupiedEntry { map: self, key })
        } else {
            Entry::Vacant(VacantEntry { map: self, key })
        }
    }
}

/// A view into a single entry in a [`HashMap`], which may either be vacant or occupied.
pub enum Entry<'a, K: MapKey, V> {
    /// An occupied entry.
    Occupied(OccupiedEntry<'a, K, V>),
    /// A vacant entry.
    Vacant(VacantEntry<'a, K, V>),
}

impl<K: MapKey + fmt::Debug, V: fmt::Debug> fmt::Debug for Entry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Occupied(entry) => f.debug_tuple("Entry::Occupied").field(entry).finish(),
            Self::Vacant(entry) => f.debug_tuple("Entry::Vacant").field(entry).finish(),
        }
    }
}

impl<'a, K: MapKey, V> Entry<'a, K, V> {
    /// Ensures a value is in the entry by inserting `default` if empty, and returns a mutable
    /// reference to the value in the entry.
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Self::Occupied(entry) => entry.into_mut(),
            Self::Vacant(entry) => entry.insert(default),
        }
    }

    /// Ensures a value is in the entry by inserting the result of `default` if empty, and returns
    /// a mutable reference to the value in the entry.
    pub fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
        match self {
            Self::Occupied(entry) => entry.into_mut(),
            Self::Vacant(entry) => entry.insert(default()),
        }
    }

    /// Ensures a value is in the entry by inserting the result of `default(key)` if empty, and
    /// returns a mutable reference to the value in the entry.
    pub fn or_insert_with_key<F: FnOnce(&K) -> V>(self, default: F) -> &'a mut V {
        match self {
            Self::Occupied(entry) => entry.into_mut(),
            Self::Vacant(entry) => {
                let value = default(entry.key());
                entry.insert(value)
            }
        }
    }

    /// Returns a reference to this entry's key.
    #[must_use]
    pub fn key(&self) -> &K {
        match self {
            Self::Occupied(entry) => entry.key(),
            Self::Vacant(entry) => entry.key(),
        }
    }

    /// Provides in-place mutable access to an occupied entry before any potential inserts.
    #[must_use]
    pub fn and_modify<F: FnOnce(&mut V)>(mut self, f: F) -> Self {
        if let Self::Occupied(ref mut entry) = self {
            f(entry.get_mut());
        }
        self
    }

    /// Ensures a value is in the entry by inserting `V::default()` if empty.
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        self.or_insert_with(Default::default)
    }
}

/// A view into an occupied entry in a [`HashMap`].
pub struct OccupiedEntry<'a, K: MapKey, V> {
    map: &'a mut HashMap<K, V>,
    key: K,
}

impl<K: MapKey + fmt::Debug, V: fmt::Debug> fmt::Debug for OccupiedEntry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OccupiedEntry")
            .field("key", &self.key)
            .field("value", self.get())
            .finish()
    }
}

impl<'a, K: MapKey, V> OccupiedEntry<'a, K, V> {
    /// Gets a reference to the key in the entry.
    #[inline(never)]
    #[must_use]
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Gets a reference to the value in the entry.
    #[inline(never)]
    #[must_use]
    pub fn get(&self) -> &V {
        self.map
            .get(self.key.as_class())
            .expect("invariant: occupied HashMap entry exists")
    }

    /// Gets a mutable reference to the value in the entry.
    #[inline(never)]
    #[must_use]
    pub fn get_mut(&mut self) -> &mut V {
        self.map
            .get_mut(self.key.as_class())
            .expect("invariant: occupied HashMap entry exists")
    }

    /// Converts the entry into a mutable reference to its value tied to the map's lifetime.
    #[inline(never)]
    #[must_use]
    pub fn into_mut(self) -> &'a mut V {
        self.map
            .get_mut(self.key.as_class())
            .expect("invariant: occupied HashMap entry exists")
    }

    /// Sets the value of the entry, returning the previous value.
    #[inline(never)]
    pub fn insert(&mut self, value: V) -> V {
        core::mem::replace(self.get_mut(), value)
    }

    /// Removes the entry from the map and returns its value.
    #[inline(never)]
    pub fn remove(self) -> V {
        self.map
            .remove(self.key.as_class())
            .expect("invariant: occupied HashMap entry exists")
    }

    /// Removes the entry from the map and returns its `(key, value)` pair.
    #[inline(never)]
    pub fn remove_entry(self) -> (K, V) {
        let value = self
            .map
            .remove(self.key.as_class())
            .expect("invariant: occupied HashMap entry exists");
        (self.key, value)
    }
}

/// A view into a vacant entry in a [`HashMap`].
pub struct VacantEntry<'a, K: MapKey, V> {
    map: &'a mut HashMap<K, V>,
    key: K,
}

impl<K: MapKey + fmt::Debug, V> fmt::Debug for VacantEntry<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VacantEntry")
            .field("key", &self.key)
            .finish()
    }
}

impl<'a, K: MapKey, V> VacantEntry<'a, K, V> {
    /// Gets a reference to the key that would be used when inserting a value.
    #[inline(never)]
    #[must_use]
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Takes ownership of the key.
    #[inline(never)]
    #[must_use]
    pub fn into_key(self) -> K {
        self.key
    }

    /// Inserts `value` into the map under this entry's key and returns a mutable reference to it.
    #[inline(never)]
    pub fn insert(self, value: V) -> &'a mut V {
        let class = self.key.as_class();
        raw::map_set(
            self.map.raw,
            class,
            MapEntry {
                value: Cell::new(Some(value)),
            },
        );
        self.map
            .get_mut(self.key.as_class())
            .expect("invariant: just-inserted HashMap entry exists")
    }
}

impl<K: MapKey, V: Clone> Clone for HashMap<K, V> {
    #[inline(never)]
    fn clone(&self) -> Self {
        let cloned = Self::new();
        for (k, v) in self.iter() {
            raw::map_set(
                cloned.raw,
                k,
                MapEntry {
                    value: Cell::new(Some(v.clone())),
                },
            );
        }
        cloned
    }
}

impl<K, V> fmt::Debug for HashMap<K, V>
where
    K: MapKey,
    K::Class: fmt::Debug,
    V: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K: MapKey, V: PartialEq> PartialEq for HashMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        self.iter()
            .all(|(k, v)| other.get(k).is_some_and(|other_v| v == other_v))
    }
}

impl<K: MapKey, V: Eq> Eq for HashMap<K, V> {}

impl<K: MapKey, V> Default for HashMap<K, V> {
    fn default() -> HashMap<K, V> {
        HashMap::new()
    }
}

impl<K: MapKey, V> core::iter::Extend<(K, V)> for HashMap<K, V> {
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        for (key, value) in iter {
            let _ = self.insert(key, value);
        }
    }
}

impl<K: MapKey, V> core::iter::FromIterator<(K, V)> for HashMap<K, V> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut map = Self::new();
        map.extend(iter);
        map
    }
}

impl<'a, K: MapKey, V> IntoIterator for &'a HashMap<K, V> {
    type Item = (&'a K::Class, &'a V);
    type IntoIter = Iter<'a, K, V>;

    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}

impl<'a, K: MapKey, V> IntoIterator for &'a mut HashMap<K, V> {
    type Item = (&'a K::Class, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}

impl<K: MapKey, V> IntoIterator for HashMap<K, V> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;

    #[inline(never)]
    fn into_iter(self) -> IntoIter<K, V> {
        if raw::map_len(self.raw) == 0 {
            return IntoIter {
                inner: Vec::new().into_iter(),
            };
        }
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: `self` is owned exclusively and every key snapshots as `K::Snapshot`.
        let keys = unsafe { raw::map_keys::<K::Snapshot>(self.raw) };
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: `self` is owned exclusively and every value is a distinct `MapEntry<V>`.
        let vals = unsafe { raw::map_values::<MapEntry<V>>(self.raw) };
        let len = keys.len().min(vals.len());
        let mut entries = Vec::with_capacity(len);
        for i in 0..len {
            if let Some(value) = vals[i].value.take() {
                entries.push((K::from_snapshot(keys[i]), value));
            }
        }
        // All `MapEntry::value` cells are now `None`, so dropping `self` is a no-op with no
        // double-drop even if a previous step unwound.
        IntoIter {
            inner: entries.into_iter(),
        }
    }
}

/// An owning iterator over the `(K, V)` entries of a [`HashMap`].
pub struct IntoIter<K, V> {
    inner: alloc::vec::IntoIter<(K, V)>,
}

impl<K, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    #[inline(never)]
    fn next(&mut self) -> Option<(K, V)> {
        self.inner.next()
    }

    #[inline(never)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for IntoIter<K, V> {}
impl<K, V> FusedIterator for IntoIter<K, V> {}

/// Mutable iterator over the entries of a [`HashMap`].
pub struct IterMut<'a, K: MapKey, V> {
    keys: &'a [K::Snapshot],
    vals: &'a [&'a MapEntry<V>],
    index: usize,
    marker: PhantomData<&'a mut HashMap<K, V>>,
}

impl<'a, K: MapKey, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K::Class, &'a mut V);

    #[inline(never)]
    fn next(&mut self) -> Option<(&'a K::Class, &'a mut V)> {
        let len = self.keys.len().min(self.vals.len());
        while self.index < len {
            let i = self.index;
            self.index = i + 1;
            #[expect(
                unsafe_code,
                reason = "yields non-aliasing &mut V from distinct MapEntry cells under &mut HashMap"
            )]
            // SAFETY: `IterMut<'a, K, V>` exclusively borrows the `HashMap` for `'a`, JS `Map`
            // keys are unique so `self.vals` contains distinct `MapEntry<V>` instances, and
            // `self.index` advances monotonically so each entry is yielded at most once.
            let value = unsafe { (*self.vals[i].value.as_ptr()).as_mut() };
            if let Some(value) = value {
                return Some((K::class_of(&self.keys[i]), value));
            }
        }
        None
    }

    #[inline(never)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self
            .keys
            .len()
            .min(self.vals.len())
            .saturating_sub(self.index);
        (remaining, Some(remaining))
    }
}

impl<K: MapKey, V> ExactSizeIterator for IterMut<'_, K, V> {}
impl<K: MapKey, V> FusedIterator for IterMut<'_, K, V> {}

/// Iterator over the keys of a [`HashMap`].
pub struct Keys<'a, K: MapKey, V> {
    keys: &'a [K::Snapshot],
    index: usize,
    marker: PhantomData<&'a (K, V)>,
}

impl<'a, K: MapKey, V> Iterator for Keys<'a, K, V> {
    type Item = &'a K::Class;

    #[inline(never)]
    fn next(&mut self) -> Option<&'a K::Class> {
        if self.index < self.keys.len() {
            let i = self.index;
            self.index = i + 1;
            return Some(K::class_of(&self.keys[i]));
        }
        None
    }

    #[inline(never)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.keys.len().saturating_sub(self.index);
        (rem, Some(rem))
    }
}

impl<K: MapKey, V> ExactSizeIterator for Keys<'_, K, V> {}
impl<K: MapKey, V> FusedIterator for Keys<'_, K, V> {}

/// Iterator over the values of a [`HashMap`].
pub struct Values<'a, K: MapKey, V> {
    vals: &'a [&'a MapEntry<V>],
    index: usize,
    marker: PhantomData<&'a (K, V)>,
}

impl<'a, K: MapKey, V> Iterator for Values<'a, K, V> {
    type Item = &'a V;

    #[inline(never)]
    fn next(&mut self) -> Option<&'a V> {
        while self.index < self.vals.len() {
            let i = self.index;
            self.index = i + 1;
            #[expect(
                unsafe_code,
                reason = "reads MapEntry Cell under shared &HashMap borrow held by Values"
            )]
            // SAFETY: `Values<'a, K, V>` holds a shared borrow of the `HashMap` for `'a`, and
            // `MapEntry::value` is only mutated when `&mut HashMap` is held.
            let value = unsafe { (*self.vals[i].value.as_ptr()).as_ref() };
            if let Some(value) = value {
                return Some(value);
            }
        }
        None
    }

    #[inline(never)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.vals.len().saturating_sub(self.index);
        (rem, Some(rem))
    }
}

impl<K: MapKey, V> ExactSizeIterator for Values<'_, K, V> {}
impl<K: MapKey, V> FusedIterator for Values<'_, K, V> {}

/// Mutable iterator over the values of a [`HashMap`].
pub struct ValuesMut<'a, K: MapKey, V> {
    vals: &'a [&'a MapEntry<V>],
    index: usize,
    marker: PhantomData<&'a mut HashMap<K, V>>,
}

impl<'a, K: MapKey, V> Iterator for ValuesMut<'a, K, V> {
    type Item = &'a mut V;

    #[inline(never)]
    fn next(&mut self) -> Option<&'a mut V> {
        while self.index < self.vals.len() {
            let i = self.index;
            self.index = i + 1;
            #[expect(
                unsafe_code,
                reason = "yields non-aliasing &mut V from distinct MapEntry cells under &mut HashMap"
            )]
            // SAFETY: `ValuesMut<'a, K, V>` exclusively borrows the `HashMap` for `'a`, JS `Map`
            // keys are unique so `self.vals` contains distinct `MapEntry<V>` instances, and
            // `self.index` advances monotonically so each entry is yielded at most once.
            let value = unsafe { (*self.vals[i].value.as_ptr()).as_mut() };
            if let Some(value) = value {
                return Some(value);
            }
        }
        None
    }

    #[inline(never)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.vals.len().saturating_sub(self.index);
        (rem, Some(rem))
    }
}

impl<K: MapKey, V> ExactSizeIterator for ValuesMut<'_, K, V> {}
impl<K: MapKey, V> FusedIterator for ValuesMut<'_, K, V> {}

/// Every entry of a [`HashMap`], over a snapshot of its keys and stored entries.
///
/// A key is yielded as the [class](MapKey::Class) it compares in, which is `&str` for every string
/// keyed map whatever the key type is written as.
pub struct Iter<'a, K: MapKey, V> {
    keys: &'a [K::Snapshot],
    vals: &'a [&'a MapEntry<V>],
    index: usize,
    marker: PhantomData<&'a K>,
}

impl<'a, K: MapKey, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K::Class, &'a V);

    #[inline(never)]
    fn next(&mut self) -> Option<(&'a K::Class, &'a V)> {
        let len = self.keys.len().min(self.vals.len());
        while self.index < len {
            let i = self.index;
            self.index = i + 1;
            #[expect(
                unsafe_code,
                reason = "reads MapEntry Cell under shared &HashMap borrow held by Iter"
            )]
            // SAFETY: `Iter<'a, K, V>` holds a shared borrow of the `HashMap` for `'a`, and
            // `MapEntry::value` is only mutated when `&mut HashMap` is held.
            let value = unsafe { (*self.vals[i].value.as_ptr()).as_ref() };
            if let Some(value) = value {
                return Some((K::class_of(&self.keys[i]), value));
            }
        }
        None
    }

    #[inline(never)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.keys.len().saturating_sub(self.index);
        (remaining, Some(remaining))
    }
}

impl<K: MapKey, V> ExactSizeIterator for Iter<'_, K, V> {}

impl<K: MapKey, V> FusedIterator for Iter<'_, K, V> {}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use core::cell::RefCell;

    use super::*;

    #[test]
    fn map_iter_is_exact_size_and_fused() {
        let keys = [10u32, 20, 30];
        let e0 = MapEntry {
            value: Cell::new(Some(100u32)),
        };
        let e1 = MapEntry {
            value: Cell::new(Some(200u32)),
        };
        let e2 = MapEntry {
            value: Cell::new(Some(300u32)),
        };
        let vals = [&e0, &e1, &e2];
        let mut iter = Iter::<u32, u32> {
            keys: &keys,
            vals: &vals,
            index: 0,
            marker: PhantomData,
        };
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert_eq!(iter.next(), Some((&10, &100)));
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.next(), Some((&20, &200)));
        assert_eq!(iter.len(), 1);
        assert_eq!(iter.next(), Some((&30, &300)));
        assert_eq!(iter.len(), 0);
        assert_eq!(iter.next(), None);
        assert_eq!(iter.next(), None);
        assert_eq!(iter.len(), 0);
    }

    #[test]
    fn drop_entry_slice_drops_every_value_once_in_order() {
        struct Track<'a> {
            id: u32,
            log: &'a RefCell<Vec<u32>>,
        }

        impl Drop for Track<'_> {
            fn drop(&mut self) {
                self.log.borrow_mut().push(self.id);
            }
        }

        let log = RefCell::new(Vec::new());
        let e0 = MapEntry {
            value: Cell::new(Some(Track { id: 1, log: &log })),
        };
        let e1 = MapEntry {
            value: Cell::new(Some(Track { id: 2, log: &log })),
        };
        let e2 = MapEntry {
            value: Cell::new(Some(Track { id: 3, log: &log })),
        };
        drop_entry_slice(&[&e0, &e1, &e2]);
        assert_eq!(*log.borrow(), alloc::vec![1, 2, 3]);
        // Entries are now empty, so a second pass is a no-op (no double-drop).
        drop_entry_slice(&[&e0, &e1, &e2]);
        assert_eq!(*log.borrow(), alloc::vec![1, 2, 3]);
        // Empty slice is a no-op.
        drop_entry_slice::<Track<'_>>(&[]);
    }

    #[test]
    fn drop_entry_slice_unwinds_and_still_drops_remaining_entries() {
        struct MaybePanic<'a> {
            id: u32,
            panic_on_drop: bool,
            log: &'a RefCell<Vec<u32>>,
        }

        impl Drop for MaybePanic<'_> {
            fn drop(&mut self) {
                self.log.borrow_mut().push(self.id);
                if self.panic_on_drop {
                    panic!("drop boom");
                }
            }
        }

        let log = RefCell::new(Vec::new());
        let e0 = MapEntry {
            value: Cell::new(Some(MaybePanic {
                id: 1,
                panic_on_drop: false,
                log: &log,
            })),
        };
        let e1 = MapEntry {
            value: Cell::new(Some(MaybePanic {
                id: 2,
                panic_on_drop: true,
                log: &log,
            })),
        };
        let e2 = MapEntry {
            value: Cell::new(Some(MaybePanic {
                id: 3,
                panic_on_drop: false,
                log: &log,
            })),
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop_entry_slice(&[&e0, &e1, &e2]);
        }));
        assert!(res.is_err());
        assert_eq!(*log.borrow(), alloc::vec![1, 2, 3]);
    }

    #[test]
    fn map_keys_values_and_iter_mut_are_exact_size_and_mutate_in_place() {
        let keys = [1u32, 2, 3];
        let e0 = MapEntry {
            value: Cell::new(Some(10u32)),
        };
        let e1 = MapEntry {
            value: Cell::new(Some(20u32)),
        };
        let e2 = MapEntry {
            value: Cell::new(Some(30u32)),
        };
        let vals = [&e0, &e1, &e2];

        let collected_keys: Vec<u32> = Keys::<u32, u32> {
            keys: &keys,
            index: 0,
            marker: PhantomData,
        }
        .copied()
        .collect();
        assert_eq!(collected_keys, alloc::vec![1, 2, 3]);

        let collected_vals: Vec<u32> = Values::<u32, u32> {
            vals: &vals,
            index: 0,
            marker: PhantomData,
        }
        .copied()
        .collect();
        assert_eq!(collected_vals, alloc::vec![10, 20, 30]);

        let mut iter_mut = IterMut::<u32, u32> {
            keys: &keys,
            vals: &vals,
            index: 0,
            marker: PhantomData,
        };
        assert_eq!(iter_mut.len(), 3);
        for (&k, v) in &mut iter_mut {
            *v += k;
        }
        assert_eq!(iter_mut.len(), 0);
        assert_eq!(iter_mut.next(), None);

        let mut values_mut = ValuesMut::<u32, u32> {
            vals: &vals,
            index: 0,
            marker: PhantomData,
        };
        for v in &mut values_mut {
            *v *= 2;
        }
        assert_eq!(e0.value.take(), Some(22));
        assert_eq!(e1.value.take(), Some(44));
        assert_eq!(e2.value.take(), Some(66));
    }
}
