//! A map that iterates in insertion order, as a JavaScript `Map` does: a new value for a key that is
//! present keeps its place, and a key that is removed and inserted again moves to the end.

use alloc::vec::Vec;
use core::borrow::Borrow;
use core::hash::Hash;
use std::collections::HashMap;

struct Entry<K, V> {
    key: K,
    value: V,
}

/// The entries stand in insertion order in a vector, and the index gives their slots. A removal
/// leaves an empty slot; the vector is compacted when more slots are empty than full, so that a
/// removal takes amortised constant time.
pub struct OrderedMap<K, V> {
    slots: Vec<Option<Entry<K, V>>>,
    index: HashMap<K, usize>,
}

impl<K: Clone + Eq + Hash + Borrow<str>, V> OrderedMap<K, V> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn contains(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    pub fn get(&self, key: &str) -> Option<&V> {
        let slot = *self.index.get(key)?;
        self.slots[slot].as_ref().map(|entry| &entry.value)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        let slot = *self.index.get(key)?;
        self.slots[slot].as_mut().map(|entry| &mut entry.value)
    }

    pub fn insert(&mut self, key: K, value: V) {
        if let Some(present) = self.get_mut(key.borrow()) {
            *present = value;
            return;
        }
        self.index.insert(key.clone(), self.slots.len());
        self.slots.push(Some(Entry { key, value }));
    }

    pub fn remove(&mut self, key: &str) {
        let Some(slot) = self.index.remove(key) else {
            return;
        };
        self.slots[slot] = None;
        if self.slots.len() > 2 * self.index.len() {
            self.compact();
        }
    }

    fn compact(&mut self) {
        self.slots.retain(Option::is_some);
        for (slot, entry) in self.slots.iter().enumerate() {
            if let Some(entry) = entry {
                self.index.insert(entry.key.clone(), slot);
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref().map(|entry| (&entry.key, &entry.value)))
    }

    pub fn keys(&self) -> Vec<&str> {
        let mut keys = Vec::with_capacity(self.len());
        for (key, _) in self.iter() {
            keys.push(key.borrow());
        }
        keys
    }

    pub fn values(&self) -> Vec<&V> {
        let mut values = Vec::with_capacity(self.len());
        for (_, value) in self.iter() {
            values.push(value);
        }
        values
    }
}

impl<K, V> IntoIterator for OrderedMap<K, V> {
    type Item = (K, V);
    type IntoIter = alloc::vec::IntoIter<(K, V)>;

    fn into_iter(self) -> Self::IntoIter {
        let entries = self.slots.into_iter().flatten();
        let pairs: Vec<_> = entries.map(|entry| (entry.key, entry.value)).collect();
        pairs.into_iter()
    }
}
