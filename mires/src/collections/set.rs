//! [`HashSet`], and iterating one.

use alloc::vec::Vec;
use core::fmt;
use core::iter::{ExactSizeIterator, FusedIterator};
use core::marker::PhantomData;

use super::key::MapKey;
use super::raw::{self, RawMap};

/// A hash set that is a host `Map` whose values are booleans.
///
/// Using the host `Map` directly avoids `Option<()>` wrapper allocations on insert and eliminates
/// per-entry lookups during iteration.
#[repr(transparent)]
pub struct HashSet<T> {
    raw: RawMap,
    marker: PhantomData<T>,
}

impl<T: MapKey> HashSet<T> {
    /// An empty set.
    #[must_use]
    pub fn new() -> HashSet<T> {
        HashSet {
            raw: raw::map_new(),
            marker: PhantomData,
        }
    }

    /// How many values the set holds.
    #[must_use]
    pub fn len(&self) -> usize {
        raw::map_len(self.raw)
    }

    /// Whether the set holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Removes every value.
    pub fn clear(&mut self) {
        raw::map_clear(self.raw)
    }

    /// Adds a value, answering whether it was new.
    pub fn insert(&mut self, value: T) -> bool {
        let class = value.as_class();
        if raw::map_has(self.raw, class) {
            return false;
        }
        raw::map_set(self.raw, class, true);
        true
    }

    /// Whether a value is in the set.
    #[must_use]
    pub fn contains(&self, value: &T::Class) -> bool {
        raw::map_has(self.raw, value)
    }

    /// Removes a value, answering whether it was there.
    pub fn remove(&mut self, value: &T::Class) -> bool {
        raw::map_del(self.raw, value)
    }

    /// Every value, in the host's insertion order.
    ///
    /// Over a snapshot of the keys, with zero per-entry map lookups.
    #[must_use]
    pub fn iter(&self) -> SetIter<'_, T> {
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every key inserted into `self.raw` snapshots as `T::Snapshot`, and the returned
        // slice is tied to `&self`.
        let keys = unsafe { raw::map_keys::<T::Snapshot>(self.raw) };
        SetIter {
            keys,
            index: 0,
            marker: PhantomData,
        }
    }
}

impl<T: MapKey> Default for HashSet<T> {
    fn default() -> HashSet<T> {
        HashSet::new()
    }
}

impl<T: MapKey> Clone for HashSet<T> {
    fn clone(&self) -> Self {
        let cloned = Self::new();
        for item in self.iter() {
            raw::map_set(cloned.raw, item, true);
        }
        cloned
    }
}

impl<T> fmt::Debug for HashSet<T>
where
    T: MapKey,
    T::Class: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl<T: MapKey> PartialEq for HashSet<T> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        self.iter().all(|item| other.contains(item))
    }
}

impl<T: MapKey> Eq for HashSet<T> {}

impl<T: MapKey> core::iter::Extend<T> for HashSet<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for item in iter {
            let _ = self.insert(item);
        }
    }
}

impl<T: MapKey> core::iter::FromIterator<T> for HashSet<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut set = Self::new();
        set.extend(iter);
        set
    }
}

impl<'a, T: MapKey> IntoIterator for &'a HashSet<T> {
    type Item = &'a T::Class;
    type IntoIter = SetIter<'a, T>;

    fn into_iter(self) -> SetIter<'a, T> {
        self.iter()
    }
}

impl<T: MapKey> IntoIterator for HashSet<T> {
    type Item = T;
    type IntoIter = SetIntoIter<T>;

    fn into_iter(self) -> SetIntoIter<T> {
        #[expect(
            unsafe_code,
            reason = "calls host JS Map FFI seam; invariants documented in SAFETY comment below"
        )]
        // SAFETY: Every key inserted into `self.raw` snapshots as `T::Snapshot`.
        let keys = unsafe { raw::map_keys::<T::Snapshot>(self.raw) };
        let items: Vec<T> = keys.iter().map(|&k| T::from_snapshot(k)).collect();
        SetIntoIter {
            inner: items.into_iter(),
        }
    }
}

/// An owning iterator over the elements of a [`HashSet`].
pub struct SetIntoIter<T> {
    inner: alloc::vec::IntoIter<T>,
}

impl<T> Iterator for SetIntoIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        self.inner.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<T> ExactSizeIterator for SetIntoIter<T> {}
impl<T> FusedIterator for SetIntoIter<T> {}

/// Every value of a [`HashSet`], over a snapshot of them.
///
/// Named apart from [`crate::collections::Iter`] because both are re-exported from one module.
pub struct SetIter<'a, T: MapKey> {
    keys: &'a [T::Snapshot],
    index: usize,
    marker: PhantomData<&'a T>,
}

impl<'a, T: MapKey> Iterator for SetIter<'a, T> {
    type Item = &'a T::Class;

    fn next(&mut self) -> Option<&'a T::Class> {
        if self.index < self.keys.len() {
            let i = self.index;
            self.index += 1;
            return Some(T::class_of(&self.keys[i]));
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.keys.len() - self.index;
        (rem, Some(rem))
    }
}

impl<T: MapKey> ExactSizeIterator for SetIter<'_, T> {}

impl<T: MapKey> FusedIterator for SetIter<'_, T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_iter_is_exact_size_and_fused() {
        let keys = [10u32, 20, 30];
        let mut iter = SetIter::<u32> {
            keys: &keys,
            index: 0,
            marker: PhantomData,
        };
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert_eq!(iter.next(), Some(&10));
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.next(), Some(&20));
        assert_eq!(iter.len(), 1);
        assert_eq!(iter.next(), Some(&30));
        assert_eq!(iter.len(), 0);
        assert_eq!(iter.next(), None);
        assert_eq!(iter.next(), None);
        assert_eq!(iter.len(), 0);
    }
}
