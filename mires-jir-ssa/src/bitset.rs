//! Dense typed bitset indexed by a newtype index ([`Idx`]).
//!
//! Prevents mixing bitsets across disjoint index spaces (such as [`crate::repr::ValueId`],
//! [`crate::repr::RBlockId`], and [`crate::repr::CellId`]) at compile time while keeping a flat
//! `Vec<u64>` backing store.
//!
//! ```compile_fail
//! use mires_jir_ssa::BitSet;
//! use mires_jir_ssa::repr::{RBlockId, ValueId};
//!
//! let mut blocks: BitSet<RBlockId> = BitSet::with_capacity(8);
//! blocks.insert(ValueId(0));
//! ```

use std::fmt;
use std::marker::PhantomData;

use rcgjs_object::index_vec::Idx;

/// A dense `u64`-word bitset whose elements are strongly typed indices `I: Idx`.
pub struct BitSet<I: Idx> {
    words: Vec<u64>,
    _marker: PhantomData<fn(&I)>,
}

impl<I: Idx> BitSet<I> {
    /// Creates an empty bitset without allocating.
    pub const fn new() -> Self {
        Self {
            words: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Creates an empty bitset with capacity for at least `num_bits` distinct indices.
    pub fn with_capacity(num_bits: usize) -> Self {
        Self {
            words: Vec::with_capacity(num_bits.div_ceil(64)),
            _marker: PhantomData,
        }
    }

    /// Inserts `idx` into the set, growing storage if needed.
    ///
    /// Returns `true` if `idx` was not previously present.
    pub fn insert(&mut self, idx: I) -> bool {
        let bit = idx.index();
        let word_idx = bit / 64;
        let mask = 1_u64 << (bit % 64);
        if word_idx >= self.words.len() {
            self.words.resize(word_idx + 1, 0);
        }
        let word = &mut self.words[word_idx];
        let changed = (*word & mask) == 0;
        *word |= mask;
        changed
    }

    /// Removes `idx` from the set.
    ///
    /// Returns `true` if `idx` was present.
    pub fn remove(&mut self, idx: I) -> bool {
        let bit = idx.index();
        let word_idx = bit / 64;
        let Some(word) = self.words.get_mut(word_idx) else {
            return false;
        };
        let mask = 1_u64 << (bit % 64);
        let present = (*word & mask) != 0;
        *word &= !mask;
        present
    }

    /// Returns whether `idx` is present in the set.
    pub fn contains(&self, idx: I) -> bool {
        let bit = idx.index();
        self.words
            .get(bit / 64)
            .is_some_and(|word| (*word & (1_u64 << (bit % 64))) != 0)
    }

    /// Removes all elements from the set without freeing capacity.
    pub fn clear(&mut self) {
        self.words.clear();
    }

    /// Returns `true` if the set contains no elements.
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&word| word == 0)
    }

    /// Returns the number of elements in the set.
    pub fn len(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Inserts every element of `other` into `self` (`self |= other`).
    ///
    /// Returns `true` if `self` gained at least one new element.
    pub fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        if other.words.len() > self.words.len() {
            let needed = other
                .words
                .iter()
                .rposition(|&word| word != 0)
                .map_or(0, |last| last + 1);
            if needed > self.words.len() {
                self.words.resize(needed, 0);
            }
        }
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            let before = *dst;
            *dst |= src;
            changed |= *dst != before;
        }
        changed
    }

    /// Retains only elements also present in `other` (`self &= other`).
    ///
    /// Returns `true` if `self` lost at least one element.
    pub fn intersect_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (index, dst) in self.words.iter_mut().enumerate() {
            let src = other.words.get(index).copied().unwrap_or(0);
            let before = *dst;
            *dst &= src;
            changed |= *dst != before;
        }
        changed
    }

    /// Removes every element of `other` from `self` (`self &= !other`).
    ///
    /// Returns `true` if `self` lost at least one element.
    pub fn subtract_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            let before = *dst;
            *dst &= !src;
            changed |= *dst != before;
        }
        changed
    }

    /// Iterates over every element in the set in ascending index order.
    pub fn iter(&self) -> BitSetIter<'_, I> {
        BitSetIter {
            words: &self.words,
            word_idx: 0,
            current: self.words.first().copied().unwrap_or(0),
            _marker: PhantomData,
        }
    }
}

impl<I: Idx> Default for BitSet<I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I: Idx> Clone for BitSet<I> {
    fn clone(&self) -> Self {
        Self {
            words: self.words.clone(),
            _marker: PhantomData,
        }
    }
}

impl<I: Idx> PartialEq for BitSet<I> {
    fn eq(&self, other: &Self) -> bool {
        let shared = self.words.len().min(other.words.len());
        self.words[..shared] == other.words[..shared]
            && self.words[shared..].iter().all(|&word| word == 0)
            && other.words[shared..].iter().all(|&word| word == 0)
    }
}

impl<I: Idx> Eq for BitSet<I> {}

impl<I: Idx + fmt::Debug> fmt::Debug for BitSet<I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl<I: Idx> FromIterator<I> for BitSet<I> {
    fn from_iter<T: IntoIterator<Item = I>>(iter: T) -> Self {
        let mut set = Self::new();
        set.extend(iter);
        set
    }
}

impl<I: Idx> Extend<I> for BitSet<I> {
    fn extend<T: IntoIterator<Item = I>>(&mut self, iter: T) {
        for idx in iter {
            self.insert(idx);
        }
    }
}

impl<'a, I: Idx> IntoIterator for &'a BitSet<I> {
    type Item = I;
    type IntoIter = BitSetIter<'a, I>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Ascending iterator over the elements present in a [`BitSet`].
pub struct BitSetIter<'a, I: Idx> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
    _marker: PhantomData<fn(&I)>,
}

impl<I: Idx> Iterator for BitSetIter<'_, I> {
    type Item = I;

    fn next(&mut self) -> Option<Self::Item> {
        while self.current == 0 {
            self.word_idx += 1;
            self.current = *self.words.get(self.word_idx)?;
        }
        let bit = self.current.trailing_zeros() as usize;
        self.current &= self.current - 1;
        Some(I::new(self.word_idx * 64 + bit))
    }
}

#[cfg(test)]
mod tests {
    use super::BitSet;
    use crate::repr::{CellId, RBlockId, ValueId};

    #[test]
    fn insert_remove_contains_and_iter_across_word_boundaries() {
        let mut values: BitSet<ValueId> = BitSet::with_capacity(16);
        assert!(values.is_empty());
        assert_eq!(values.len(), 0);
        assert!(!values.contains(ValueId(0)));

        let sample = [0, 1, 63, 64, 65, 127, 128, 255];
        for id in sample {
            assert!(values.insert(ValueId(id)));
            assert!(!values.insert(ValueId(id)));
        }
        assert!(!values.is_empty());
        assert_eq!(values.len(), sample.len());
        for id in sample {
            assert!(values.contains(ValueId(id)));
        }
        assert!(!values.contains(ValueId(2)));
        assert!(!values.contains(ValueId(256)));

        let collected: Vec<ValueId> = values.iter().collect();
        assert_eq!(
            collected,
            sample.into_iter().map(ValueId).collect::<Vec<_>>()
        );

        assert!(values.remove(ValueId(64)));
        assert!(!values.remove(ValueId(64)));
        assert!(!values.remove(ValueId(999)));
        assert!(!values.contains(ValueId(64)));
        assert_eq!(values.len(), sample.len() - 1);

        values.clear();
        assert!(values.is_empty());
        assert_eq!(values.len(), 0);
        assert_eq!(values.iter().next(), None);
    }

    #[test]
    fn union_intersect_subtract_and_trailing_zero_equality() {
        let mut a: BitSet<RBlockId> = [RBlockId(1), RBlockId(64), RBlockId(130)]
            .into_iter()
            .collect();
        let mut b: BitSet<RBlockId> = [RBlockId(2), RBlockId(64), RBlockId(200)]
            .into_iter()
            .collect();

        // Removing the highest bit leaves trailing zero words, which must not break equality.
        let mut trimmed = BitSet::new();
        trimmed.insert(RBlockId(1));
        trimmed.insert(RBlockId(64));
        trimmed.insert(RBlockId(130));
        trimmed.insert(RBlockId(500));
        assert!(trimmed.remove(RBlockId(500)));
        assert_eq!(a, trimmed);

        assert!(a.union_with(&b));
        assert!(!a.union_with(&b));
        assert_eq!(
            a.iter().collect::<Vec<_>>(),
            vec![
                RBlockId(1),
                RBlockId(2),
                RBlockId(64),
                RBlockId(130),
                RBlockId(200),
            ]
        );

        assert!(b.intersect_with(&trimmed));
        assert!(!b.intersect_with(&trimmed));
        assert_eq!(b.iter().collect::<Vec<_>>(), vec![RBlockId(64)]);

        assert!(a.subtract_with(&b));
        assert!(!a.subtract_with(&b));
        assert_eq!(
            a.iter().collect::<Vec<_>>(),
            vec![RBlockId(1), RBlockId(2), RBlockId(130), RBlockId(200)]
        );
    }

    #[test]
    fn distinct_index_spaces_and_debug_format() {
        let cells: BitSet<CellId> = [CellId(3), CellId(0)].into_iter().collect();
        assert_eq!(format!("{cells:?}"), "{CellId(0), CellId(3)}");
        assert_eq!(
            (&cells).into_iter().collect::<Vec<_>>(),
            vec![CellId(0), CellId(3)]
        );
    }
}
