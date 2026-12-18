//! [`HashMap`], and iterating one.

use core::cell::Cell;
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
}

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
}
