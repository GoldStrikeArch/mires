//! Map.js of Immutable.js 5.2.1 for `i32` values: a persistent hash trie, 32 ways per level.
//!
//! The original marks the nodes that a `withMutations` session made with the session's owner id,
//! and edits them in place. Here those are the nodes that one handle holds. An update of a map
//! starts from a second handle on its root, so every node of the map is shared, and the update
//! copies the whole path as the original does. A session starts the same way, and then holds the
//! only handle on the nodes it made.

use std::cell::OnceCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::hash::Key;

const SHIFT: u32 = 5;
const SIZE: usize = 32;
const MASK: u32 = 31;
const MAX_ARRAY_MAP_SIZE: usize = 8;
const MAX_BITMAP_INDEXED_SIZE: usize = 16;
const MIN_HASH_ARRAY_MAP_SIZE: usize = 8;
const MIN_HASH_COLLISION_INDEX_SIZE: usize = 16;

struct Entry<K> {
    key: K,
    value: i32,
}

type Entries<K> = Vec<Rc<Entry<K>>>;

enum Node<K> {
    ArrayMap(Entries<K>),
    BitmapIndexed {
        bitmap: u32,
        nodes: Vec<Rc<Node<K>>>,
    },
    HashArrayMap {
        count: usize,
        nodes: Vec<Option<Rc<Node<K>>>>,
    },
    HashCollision {
        key_hash: i32,
        entries: Entries<K>,
        /// Entry positions by secondary hash, built on demand for a large node.
        index: OnceCell<HashMap<i32, Vec<usize>>>,
    },
    Value {
        key_hash: i32,
        entry: Rc<Entry<K>>,
    },
}

/// What an update makes of a node.
enum Updated<K> {
    /// The node itself: nothing changed, or it changed in place.
    Same,
    /// Nothing is left.
    Removed,
    Replaced(Rc<Node<K>>),
}

/// The `didAlter` and `didChangeSize` flags that an update sets for its caller.
#[derive(Default)]
struct Change {
    altered: bool,
    size: bool,
}

fn fragment(key_hash: i32, shift: u32) -> usize {
    (key_hash as u32 >> shift & MASK) as usize
}

fn new_entry<K>(key: K, value: i32) -> Rc<Entry<K>> {
    Rc::new(Entry { key, value })
}

fn new_value<K>(key_hash: i32, entry: Rc<Entry<K>>) -> Rc<Node<K>> {
    Rc::new(Node::Value { key_hash, entry })
}

fn scan<K: Key>(entries: &[Rc<Entry<K>>], key: &K) -> Option<usize> {
    entries.iter().position(|entry| entry.key == *key)
}

fn build_index<K: Key>(entries: &[Rc<Entry<K>>]) -> HashMap<i32, Vec<usize>> {
    let mut index: HashMap<i32, Vec<usize>> = HashMap::new();
    for (position, entry) in entries.iter().enumerate() {
        index
            .entry(entry.key.hash_collision())
            .or_default()
            .push(position);
    }
    index
}

/// The position of the key in a collision node. Reads and in-place updates build the index of a
/// large node; a persistent update copies the entries anyway and does not.
fn position_of<K: Key>(
    entries: &[Rc<Entry<K>>],
    index: &OnceCell<HashMap<i32, Vec<usize>>>,
    key: &K,
    build: bool,
) -> Option<usize> {
    let index = if build && entries.len() >= MIN_HASH_COLLISION_INDEX_SIZE {
        Some(index.get_or_init(|| build_index(entries)))
    } else {
        index.get()
    };
    match index {
        None => scan(entries, key),
        Some(index) => {
            let positions = index.get(&key.hash_collision())?;
            positions
                .iter()
                .copied()
                .find(|&position| entries[position].key == *key)
        }
    }
}

/// Sets or removes the key at the position. A removal moves the last entry into the gap.
fn change_entries<K>(entries: &mut Entries<K>, idx: Option<usize>, key: K, value: Option<i32>) {
    match (idx, value) {
        (Some(idx), None) => {
            entries.swap_remove(idx);
        }
        (Some(idx), Some(value)) => entries[idx] = new_entry(key, value),
        (None, Some(value)) => entries.push(new_entry(key, value)),
        (None, None) => {}
    }
}

impl<K: Key> Node<K> {
    /// The value of the key. The hash is computed when a node first needs it.
    fn find(&self, shift: u32, key_hash: Option<i32>, key: &K) -> Option<i32> {
        match self {
            Node::ArrayMap(entries) => scan(entries, key).map(|idx| entries[idx].value),
            Node::BitmapIndexed { bitmap, nodes } => {
                let key_hash = key_hash.unwrap_or_else(|| key.hash());
                let bit = 1u32 << fragment(key_hash, shift);
                if bitmap & bit == 0 {
                    return None;
                }
                nodes[pop_count(bitmap & (bit - 1))].find(shift + SHIFT, Some(key_hash), key)
            }
            Node::HashArrayMap { nodes, .. } => {
                let key_hash = key_hash.unwrap_or_else(|| key.hash());
                let node = nodes[fragment(key_hash, shift)].as_ref()?;
                node.find(shift + SHIFT, Some(key_hash), key)
            }
            Node::HashCollision { entries, index, .. } => {
                position_of(entries, index, key, true).map(|idx| entries[idx].value)
            }
            Node::Value { entry, .. } => (entry.key == *key).then_some(entry.value),
        }
    }

    fn is_leaf(&self) -> bool {
        matches!(self, Node::Value { .. } | Node::HashCollision { .. })
    }

    fn iterate(&self, visit: &mut impl FnMut(&K, i32)) {
        match self {
            Node::ArrayMap(entries) | Node::HashCollision { entries, .. } => {
                for entry in entries {
                    visit(&entry.key, entry.value);
                }
            }
            Node::BitmapIndexed { nodes, .. } => {
                for node in nodes {
                    node.iterate(visit);
                }
            }
            Node::HashArrayMap { nodes, .. } => {
                for node in nodes.iter().flatten() {
                    node.iterate(visit);
                }
            }
            Node::Value { entry, .. } => visit(&entry.key, entry.value),
        }
    }
}

/// Sets the key to the value, or removes it when there is none, in the node behind the handle. The
/// node changes in place if this is its only handle.
fn update<K: Key>(
    this: &mut Rc<Node<K>>,
    shift: u32,
    key_hash: Option<i32>,
    key: K,
    value: Option<i32>,
    change: &mut Change,
) -> Updated<K> {
    match &**this {
        Node::ArrayMap(_) => update_array_map(this, key, value, change),
        Node::BitmapIndexed { .. } => {
            let key_hash = key_hash.unwrap_or_else(|| key.hash());
            update_bitmap_indexed(this, shift, key_hash, key, value, change)
        }
        Node::HashArrayMap { .. } => {
            let key_hash = key_hash.unwrap_or_else(|| key.hash());
            update_hash_array_map(this, shift, key_hash, key, value, change)
        }
        Node::HashCollision { .. } => {
            let key_hash = key_hash.unwrap_or_else(|| key.hash());
            update_hash_collision(this, shift, key_hash, key, value, change)
        }
        Node::Value { .. } => update_value(this, shift, key, value, change),
    }
}

/// The update of an empty slot.
fn insert_value<K>(key_hash: i32, key: K, value: Option<i32>, change: &mut Change) -> Updated<K> {
    let Some(value) = value else {
        return Updated::Same;
    };
    change.altered = true;
    change.size = true;
    Updated::Replaced(new_value(key_hash, new_entry(key, value)))
}

fn update_array_map<K: Key>(
    this: &mut Rc<Node<K>>,
    key: K,
    value: Option<i32>,
    change: &mut Change,
) -> Updated<K> {
    let Node::ArrayMap(entries) = &**this else {
        return Updated::Same;
    };
    let idx = scan(entries, &key);
    if idx.map(|idx| entries[idx].value) == value {
        return Updated::Same;
    }
    change.altered = true;
    change.size |= value.is_none() || idx.is_none();
    match value {
        None if entries.len() == 1 => return Updated::Removed,
        Some(value) if idx.is_none() && entries.len() >= MAX_ARRAY_MAP_SIZE => {
            return Updated::Replaced(create_nodes(entries, key, value));
        }
        _ => {}
    }
    if let Some(Node::ArrayMap(entries)) = Rc::get_mut(this) {
        change_entries(entries, idx, key, value);
        return Updated::Same;
    }
    let mut entries = entries_of(this);
    change_entries(&mut entries, idx, key, value);
    Updated::Replaced(Rc::new(Node::ArrayMap(entries)))
}

/// `arrCopy` of the entries of an array map or a collision node.
fn entries_of<K>(node: &Node<K>) -> Entries<K> {
    match node {
        Node::ArrayMap(entries) | Node::HashCollision { entries, .. } => entries.clone(),
        _ => Vec::new(),
    }
}

fn update_bitmap_indexed<K: Key>(
    this: &mut Rc<Node<K>>,
    shift: u32,
    key_hash: i32,
    key: K,
    value: Option<i32>,
    change: &mut Change,
) -> Updated<K> {
    let Node::BitmapIndexed { bitmap, nodes } = &**this else {
        return Updated::Same;
    };
    let bitmap = *bitmap;
    let frag = fragment(key_hash, shift);
    let bit = 1u32 << frag;
    let exists = bitmap & bit != 0;
    if !exists && value.is_none() {
        return Updated::Same;
    }
    let idx = pop_count(bitmap & (bit - 1));
    let updated = if !exists {
        insert_value(key_hash, key, value, change)
    } else {
        let mut shared = Rc::clone(&nodes[idx]);
        let child = match Rc::get_mut(this) {
            Some(Node::BitmapIndexed { nodes, .. }) => {
                drop(shared);
                &mut nodes[idx]
            }
            _ => &mut shared,
        };
        update(child, shift + SHIFT, Some(key_hash), key, value, change)
    };

    let Node::BitmapIndexed { nodes, .. } = &**this else {
        return Updated::Same;
    };
    match &updated {
        Updated::Same => return Updated::Same,
        Updated::Replaced(node) if !exists && nodes.len() >= MAX_BITMAP_INDEXED_SIZE => {
            return Updated::Replaced(expand_nodes(nodes, bitmap, frag, Rc::clone(node)));
        }
        Updated::Removed if nodes.len() == 2 && nodes[idx ^ 1].is_leaf() => {
            return Updated::Replaced(Rc::clone(&nodes[idx ^ 1]));
        }
        Updated::Replaced(node) if exists && nodes.len() == 1 && node.is_leaf() => return updated,
        _ => {}
    }

    if let Some(Node::BitmapIndexed { bitmap, nodes }) = Rc::get_mut(this) {
        match updated {
            Updated::Replaced(node) if exists => nodes[idx] = node,
            Updated::Replaced(node) => {
                *bitmap |= bit;
                nodes.insert(idx, node);
            }
            _ => {
                *bitmap ^= bit;
                nodes.remove(idx);
            }
        }
        return Updated::Same;
    }
    let Node::BitmapIndexed { nodes, .. } = &**this else {
        return Updated::Same;
    };
    Updated::Replaced(Rc::new(match updated {
        Updated::Replaced(node) if exists => {
            let mut nodes = nodes.clone();
            nodes[idx] = node;
            Node::BitmapIndexed { bitmap, nodes }
        }
        Updated::Replaced(node) => Node::BitmapIndexed {
            bitmap: bitmap | bit,
            nodes: splice_in(nodes, idx, node),
        },
        _ => Node::BitmapIndexed {
            bitmap: bitmap ^ bit,
            nodes: splice_out(nodes, idx),
        },
    }))
}

fn splice_in<T: Clone>(items: &[T], idx: usize, item: T) -> Vec<T> {
    let mut longer = Vec::with_capacity(items.len() + 1);
    longer.extend_from_slice(&items[..idx]);
    longer.push(item);
    longer.extend_from_slice(&items[idx..]);
    longer
}

fn splice_out<T: Clone>(items: &[T], idx: usize) -> Vec<T> {
    let mut shorter = Vec::with_capacity(items.len() - 1);
    shorter.extend_from_slice(&items[..idx]);
    shorter.extend_from_slice(&items[idx + 1..]);
    shorter
}

fn update_hash_array_map<K: Key>(
    this: &mut Rc<Node<K>>,
    shift: u32,
    key_hash: i32,
    key: K,
    value: Option<i32>,
    change: &mut Change,
) -> Updated<K> {
    let Node::HashArrayMap { count, nodes } = &**this else {
        return Updated::Same;
    };
    let count = *count;
    let idx = fragment(key_hash, shift);
    let exists = nodes[idx].is_some();
    let updated = match nodes[idx].clone() {
        None => insert_value(key_hash, key, value, change),
        Some(mut shared) => {
            let child = match Rc::get_mut(this) {
                Some(Node::HashArrayMap { nodes, .. }) => match &mut nodes[idx] {
                    Some(child) => {
                        drop(shared);
                        child
                    }
                    None => return Updated::Same,
                },
                _ => &mut shared,
            };
            update(child, shift + SHIFT, Some(key_hash), key, value, change)
        }
    };
    let (node, new_count) = match updated {
        Updated::Same => return Updated::Same,
        Updated::Replaced(node) => (Some(node), if exists { count } else { count + 1 }),
        Updated::Removed => (None, count - 1),
    };
    if let Node::HashArrayMap { nodes, .. } = &**this {
        if node.is_none() && new_count < MIN_HASH_ARRAY_MAP_SIZE {
            return Updated::Replaced(pack_nodes(nodes, new_count, idx));
        }
    }
    if let Some(Node::HashArrayMap { count, nodes }) = Rc::get_mut(this) {
        *count = new_count;
        nodes[idx] = node;
        return Updated::Same;
    }
    let Node::HashArrayMap { nodes, .. } = &**this else {
        return Updated::Same;
    };
    let mut nodes = nodes.clone();
    nodes[idx] = node;
    Updated::Replaced(Rc::new(Node::HashArrayMap {
        count: new_count,
        nodes,
    }))
}

fn update_hash_collision<K: Key>(
    this: &mut Rc<Node<K>>,
    shift: u32,
    key_hash: i32,
    key: K,
    value: Option<i32>,
    change: &mut Change,
) -> Updated<K> {
    let is_editable = Rc::get_mut(this).is_some();
    let Node::HashCollision {
        key_hash: node_hash,
        entries,
        index,
    } = &**this
    else {
        return Updated::Same;
    };
    if key_hash != *node_hash {
        let Some(value) = value else {
            return Updated::Same;
        };
        change.altered = true;
        change.size = true;
        let entry = new_entry(key, value);
        return Updated::Replaced(merge_into_node(this, *node_hash, shift, key_hash, entry));
    }
    let idx = position_of(entries, index, &key, is_editable);
    if idx.map(|idx| entries[idx].value) == value {
        return Updated::Same;
    }
    change.altered = true;
    change.size |= value.is_none() || idx.is_none();
    if let (Some(idx), None, 2) = (idx, value, entries.len()) {
        return Updated::Replaced(new_value(key_hash, Rc::clone(&entries[idx ^ 1])));
    }
    if let Some(Node::HashCollision { entries, index, .. }) = Rc::get_mut(this) {
        if value.is_none() {
            // The removal moves an entry: drop the stale index.
            index.take();
        } else if let (None, Some(index)) = (idx, index.get_mut()) {
            index
                .entry(key.hash_collision())
                .or_default()
                .push(entries.len());
        }
        change_entries(entries, idx, key, value);
        return Updated::Same;
    }
    let mut entries = entries_of(this);
    change_entries(&mut entries, idx, key, value);
    Updated::Replaced(Rc::new(Node::HashCollision {
        key_hash,
        entries,
        index: OnceCell::new(),
    }))
}

fn update_value<K: Key>(
    this: &mut Rc<Node<K>>,
    shift: u32,
    key: K,
    value: Option<i32>,
    change: &mut Change,
) -> Updated<K> {
    let Node::Value {
        key_hash: node_hash,
        entry,
    } = &**this
    else {
        return Updated::Same;
    };
    let node_hash = *node_hash;
    let key_match = entry.key == key;
    if key_match.then_some(entry.value) == value {
        return Updated::Same;
    }
    change.altered = true;
    let Some(value) = value else {
        change.size = true;
        return Updated::Removed;
    };
    if !key_match {
        change.size = true;
        let key_hash = key.hash();
        let entry = new_entry(key, value);
        return Updated::Replaced(merge_into_node(this, node_hash, shift, key_hash, entry));
    }
    if let Some(Node::Value { entry, .. }) = Rc::get_mut(this) {
        // An older map may still hold the entry itself.
        match Rc::get_mut(entry) {
            Some(entry) => entry.value = value,
            None => *entry = new_entry(key, value),
        }
        return Updated::Same;
    }
    Updated::Replaced(new_value(node_hash, new_entry(key, value)))
}

/// `mergeIntoNode` for a leaf with the hash `node_hash`. Only a value node can meet its own hash
/// here.
fn merge_into_node<K>(
    node: &Rc<Node<K>>,
    node_hash: i32,
    shift: u32,
    key_hash: i32,
    entry: Rc<Entry<K>>,
) -> Rc<Node<K>> {
    if let Node::Value { entry: first, .. } = &**node {
        if node_hash == key_hash {
            return Rc::new(Node::HashCollision {
                key_hash,
                entries: vec![Rc::clone(first), entry],
                index: OnceCell::new(),
            });
        }
    }
    let idx1 = fragment(node_hash, shift);
    let idx2 = fragment(key_hash, shift);
    let nodes = if idx1 == idx2 {
        vec![merge_into_node(
            node,
            node_hash,
            shift + SHIFT,
            key_hash,
            entry,
        )]
    } else {
        let added = new_value(key_hash, entry);
        if idx1 < idx2 {
            vec![Rc::clone(node), added]
        } else {
            vec![added, Rc::clone(node)]
        }
    };
    Rc::new(Node::BitmapIndexed {
        bitmap: 1 << idx1 | 1 << idx2,
        nodes,
    })
}

/// Replaces a full array map by a trie, built in place.
fn create_nodes<K: Key>(entries: &[Rc<Entry<K>>], key: K, value: i32) -> Rc<Node<K>> {
    let mut root = new_value(key.hash(), new_entry(key, value));
    let mut ignored = Change::default();
    for entry in entries {
        let updated = update(
            &mut root,
            0,
            None,
            entry.key.clone(),
            Some(entry.value),
            &mut ignored,
        );
        if let Updated::Replaced(node) = updated {
            root = node;
        }
    }
    root
}

fn pack_nodes<K>(nodes: &[Option<Rc<Node<K>>>], count: usize, excluding: usize) -> Rc<Node<K>> {
    let mut bitmap = 0;
    let mut packed = Vec::with_capacity(count);
    for (i, node) in nodes.iter().enumerate() {
        if let Some(node) = node {
            if i != excluding {
                bitmap |= 1 << i;
                packed.push(Rc::clone(node));
            }
        }
    }
    Rc::new(Node::BitmapIndexed {
        bitmap,
        nodes: packed,
    })
}

fn expand_nodes<K>(
    nodes: &[Rc<Node<K>>],
    bitmap: u32,
    including: usize,
    node: Rc<Node<K>>,
) -> Rc<Node<K>> {
    let mut count = 0;
    let mut expanded = Vec::with_capacity(SIZE);
    for i in 0..SIZE {
        if bitmap >> i & 1 != 0 {
            expanded.push(Some(Rc::clone(&nodes[count])));
            count += 1;
        } else {
            expanded.push(None);
        }
    }
    expanded[including] = Some(node);
    Rc::new(Node::HashArrayMap {
        count: count + 1,
        nodes: expanded,
    })
}

fn pop_count(mut x: u32) -> usize {
    x -= x >> 1 & 0x5555_5555;
    x = (x & 0x3333_3333) + (x >> 2 & 0x3333_3333);
    x = (x + (x >> 4)) & 0x0f0f_0f0f;
    x += x >> 8;
    x += x >> 16;
    (x & 0x7f) as usize
}

pub struct Map<K> {
    size: i32,
    root: Option<Rc<Node<K>>>,
}

/// A second handle on the same trie.
impl<K> Clone for Map<K> {
    fn clone(&self) -> Self {
        Map {
            size: self.size,
            root: self.root.clone(),
        }
    }
}

impl<K: Key> Map<K> {
    pub fn new() -> Self {
        Map {
            size: 0,
            root: None,
        }
    }

    pub fn len(&self) -> i32 {
        self.size
    }

    pub fn get(&self, key: &K) -> Option<i32> {
        self.root.as_ref()?.find(0, None, key)
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    pub fn set(&self, key: K, value: i32) -> Self {
        self.with_mutations(|draft| draft.insert(key, value))
    }

    pub fn delete(&self, key: K) -> Self {
        self.with_mutations(|draft| draft.remove(key))
    }

    pub fn update(&self, key: K, not_set: i32, updater: impl FnOnce(i32) -> i32) -> Self {
        let value = self.get(&key).unwrap_or(not_set);
        let updated = updater(value);
        if updated == value {
            self.clone()
        } else {
            self.set(key, updated)
        }
    }

    /// Runs a session that may change its draft in place. This map does not change.
    pub fn with_mutations(&self, session: impl FnOnce(&mut Self)) -> Self {
        let mut draft = self.clone();
        session(&mut draft);
        draft
    }

    /// `set` on a draft.
    pub fn insert(&mut self, key: K, value: i32) {
        self.change(key, Some(value));
    }

    /// `delete` on a draft.
    pub fn remove(&mut self, key: K) {
        self.change(key, None);
    }

    /// `updateMap`
    fn change(&mut self, key: K, value: Option<i32>) {
        let Some(root) = &mut self.root else {
            if let Some(value) = value {
                self.size = 1;
                self.root = Some(Rc::new(Node::ArrayMap(vec![new_entry(key, value)])));
            }
            return;
        };
        let mut change = Change::default();
        match update(root, 0, None, key, value, &mut change) {
            Updated::Same => {}
            Updated::Removed => self.root = None,
            Updated::Replaced(node) => self.root = Some(node),
        }
        if change.altered && change.size {
            self.size += if value.is_none() { -1 } else { 1 };
        }
    }

    pub fn for_each(&self, mut visit: impl FnMut(&K, i32)) {
        if let Some(root) = &self.root {
            root.iterate(&mut visit);
        }
    }
}
