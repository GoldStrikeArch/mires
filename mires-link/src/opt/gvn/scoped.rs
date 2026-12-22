//! Undo-logged scoped tables used during GVN's iterative dominator-tree walk.

use std::hash::Hash;

use crate::fast_hash::LookupMap;
use crate::jir::repr::ValueId;

/// Undo-logged scoped hash map with O(1) `clear` and exact LIFO rollback.
pub(super) struct ScopedMap<K, V> {
    map: LookupMap<K, V>,
    undo: Vec<Undo<K, V>>,
    record_undo: bool,
}

enum Undo<K, V> {
    Insert(K),
    Replace(K, V),
    Remove(K, V),
    Clear(LookupMap<K, V>),
}

impl<K: Eq + Hash + Clone, V> ScopedMap<K, V> {
    pub(super) fn new(record_undo: bool) -> Self {
        Self {
            map: LookupMap::new(),
            undo: Vec::new(),
            record_undo,
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub(super) fn mark(&self) -> usize {
        self.undo.len()
    }

    #[inline]
    pub(super) fn get(&self, key: &K) -> Option<&V> {
        self.map.get(key)
    }

    pub(super) fn insert(&mut self, key: K, value: V) {
        if !self.record_undo {
            self.map.insert(key, value);
            return;
        }
        match self.map.insert(key.clone(), value) {
            None => self.undo.push(Undo::Insert(key)),
            Some(prev) => self.undo.push(Undo::Replace(key, prev)),
        }
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) {
        if self.map.is_empty() {
            return;
        }
        if !self.record_undo {
            self.map.retain(|k, v| keep(k, v));
            return;
        }
        let undo = &mut self.undo;
        self.map
            .retain_with_removed_unordered(keep, |key, prev| undo.push(Undo::Remove(key, prev)));
    }

    pub(super) fn clear(&mut self) {
        if !self.map.is_empty() {
            if !self.record_undo {
                self.map.clear();
                return;
            }
            let saved = std::mem::take(&mut self.map);
            self.undo.push(Undo::Clear(saved));
        }
    }

    pub(super) fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            match self.undo.pop().expect("undo len > mark") {
                Undo::Insert(key) => {
                    self.map.remove(&key);
                }
                Undo::Replace(key, prev) | Undo::Remove(key, prev) => {
                    self.map.insert(key, prev);
                }
                Undo::Clear(saved) => {
                    self.map = saved;
                }
            }
        }
    }
}

/// Lazily allocated dense `ValueId`-indexed scoped map with O(1) lookup, O(1) empty check, and
/// LIFO rollback. Avoids hashing on every operand in `resolve_subst` and `known_val`.
pub(super) struct ScopedDenseMap<V: Copy> {
    len: usize,
    slots: Vec<Option<V>>,
    undo: Vec<(ValueId, Option<V>)>,
    active: usize,
    record_undo: bool,
}

impl<V: Copy> ScopedDenseMap<V> {
    pub(super) fn new(len: usize, record_undo: bool) -> Self {
        Self {
            len,
            slots: Vec::new(),
            undo: Vec::new(),
            active: 0,
            record_undo,
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.active == 0
    }

    #[inline]
    pub(super) fn mark(&self) -> usize {
        self.undo.len()
    }

    #[inline]
    pub(super) fn get(&self, key: ValueId) -> Option<V> {
        if self.active == 0 {
            return None;
        }
        self.slots.get(key.0 as usize).copied().flatten()
    }

    #[inline]
    pub(super) fn insert(&mut self, key: ValueId, value: V) {
        if self.slots.is_empty() {
            self.slots.resize(self.len, None);
        }
        let slot = &mut self.slots[key.0 as usize];
        let prev = *slot;
        if prev.is_none() {
            self.active += 1;
        }
        *slot = Some(value);
        if self.record_undo {
            self.undo.push((key, prev));
        }
    }

    pub(super) fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            let (key, prev) = self.undo.pop().expect("undo len > mark");
            let slot = &mut self.slots[key.0 as usize];
            if slot.is_some() && prev.is_none() {
                self.active -= 1;
            } else if slot.is_none() && prev.is_some() {
                self.active += 1;
            }
            *slot = prev;
        }
    }
}
