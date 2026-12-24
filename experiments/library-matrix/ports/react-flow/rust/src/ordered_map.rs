//! A map that iterates in insertion order, as a JavaScript `Map` does: a new value for a key that is
//! present keeps its place, and a key that is removed and inserted again moves to the end.

use std::collections::HashMap;

#[derive(Clone)]
struct Entry<V> {
    key: String,
    value: V,
}

/// The entries stand in insertion order in a vector, and the index gives their slots. A removal
/// leaves an empty slot; the vector is compacted when more slots are empty than full, so that a
/// removal takes amortised constant time.
#[derive(Clone)]
pub struct OrderedMap<V> {
    slots: Vec<Option<Entry<V>>>,
    index: HashMap<String, usize>,
}

impl<V> OrderedMap<V> {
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

    pub fn insert(&mut self, key: String, value: V) {
        if let Some(&slot) = self.index.get(key.as_str()) {
            self.slots[slot] = Some(Entry { key, value });
            return;
        }
        self.index.insert(key.clone(), self.slots.len());
        self.slots.push(Some(Entry { key, value }));
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.index.clear();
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

    pub fn iter(&self) -> impl Iterator<Item = (&String, &V)> {
        self.slots
            .iter()
            .filter_map(|slot| slot.as_ref().map(|entry| (&entry.key, &entry.value)))
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.iter().map(|(key, _)| key)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, value)| value)
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.slots
            .iter_mut()
            .flatten()
            .map(|entry| &mut entry.value)
    }
}
