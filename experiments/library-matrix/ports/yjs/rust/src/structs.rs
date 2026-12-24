//! ID, AbstractStruct, GC and Item of yjs/src/structs. The operations that reach other structs are
//! methods of the store, which owns all of them.

use alloc::rc::Rc;
use alloc::vec::Vec;
use core::mem;

use mires::collections::HashSet;

use crate::arena::{Arena, Handle};
use crate::content::Content;
use crate::lib0::Encoder;
use crate::store::StructStore;
use crate::transaction::Transaction;
use crate::types::{Type, TypeId};

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Id {
    pub client: u32,
    pub clock: u32,
}

pub type ItemId = Handle<Struct>;

const KEEP: u8 = 1;
const COUNTABLE: u8 = 2;
const DELETED: u8 = 4;
const MARKER: u8 = 8;

/// The type that holds an item.
#[derive(Clone, Copy)]
pub enum Parent {
    None,
    /// The item that holds the type, until `get_missing` resolves it.
    Id(Id),
    Type(TypeId),
}

/// An item, or a GC, whose content is [`Content::Gc`].
pub struct Struct {
    pub id: Id,
    pub length: u32,
    info: u8,
    pub left: Option<ItemId>,
    /// The id of the item that was originally to the left.
    pub origin: Option<Id>,
    pub right: Option<ItemId>,
    /// The id of the item that was originally to the right.
    pub right_origin: Option<Id>,
    pub parent: Parent,
    /// The key in a map, or `None` for an element of a list.
    pub parent_sub: Option<Rc<str>>,
    /// Set by an undo manager only.
    redone: Option<Id>,
    pub content: Content,
}

impl Struct {
    pub fn gc(id: Id, length: u32) -> Self {
        Self {
            id,
            length,
            info: DELETED,
            left: None,
            origin: None,
            right: None,
            right_origin: None,
            parent: Parent::None,
            parent_sub: None,
            redone: None,
            content: Content::Gc,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the constructor of Item has these parameters"
    )]
    pub fn item(
        id: Id,
        left: Option<ItemId>,
        origin: Option<Id>,
        right: Option<ItemId>,
        right_origin: Option<Id>,
        parent: Parent,
        parent_sub: Option<Rc<str>>,
        content: Content,
    ) -> Self {
        Self {
            id,
            length: content.len(),
            info: if content.is_countable() { COUNTABLE } else { 0 },
            left,
            origin,
            right,
            right_origin,
            parent,
            parent_sub,
            redone: None,
            content,
        }
    }

    pub fn is_gc(&self) -> bool {
        matches!(self.content, Content::Gc)
    }

    pub fn deleted(&self) -> bool {
        self.info & DELETED > 0
    }

    fn mark_deleted(&mut self) {
        self.info |= DELETED;
    }

    pub fn countable(&self) -> bool {
        self.info & COUNTABLE > 0
    }

    pub fn keep(&self) -> bool {
        self.info & KEEP > 0
    }

    pub fn marker(&self) -> bool {
        self.info & MARKER > 0
    }

    pub fn set_marker(&mut self, is_marked: bool) {
        if self.marker() != is_marked {
            self.info ^= MARKER;
        }
    }

    pub fn last_id(&self) -> Id {
        Id {
            client: self.id.client,
            clock: self.id.clock + self.length - 1,
        }
    }

    /// The clock after the last element.
    pub fn end(&self) -> u32 {
        self.id.clock + self.length
    }

    /// The type that holds this item, once it is integrated.
    pub fn parent_type(&self) -> TypeId {
        match self.parent {
            Parent::Type(parent) => parent,
            Parent::None | Parent::Id(_) => {
                unreachable!("the parent of an integrated item is resolved")
            }
        }
    }
}

/// The leftmost item of a key.
fn leftmost(items: &Arena<Struct>, last: Option<ItemId>) -> Option<ItemId> {
    let mut o = last?;
    while let Some(left) = items[o].left {
        o = left;
    }
    Some(o)
}

impl StructStore {
    /// Splits `left` at `diff` and returns the right part, which the caller puts into the store.
    pub fn split_item(&mut self, transaction: &mut Transaction, left: ItemId, diff: u32) -> ItemId {
        let item = &mut self.items[left];
        let Id { client, clock } = item.id;
        let content = item.content.splice(diff);
        let mut split = Struct::item(
            Id {
                client,
                clock: clock + diff,
            },
            Some(left),
            Some(Id {
                client,
                clock: clock + diff - 1,
            }),
            item.right,
            item.right_origin,
            item.parent,
            item.parent_sub.clone(),
            content,
        );
        split.info |= item.info & (DELETED | KEEP);
        if let Some(redone) = item.redone {
            split.redone = Some(Id {
                client: redone.client,
                clock: redone.clock + diff,
            });
        }
        item.length = diff;
        let id = split.id;
        let next = split.right;
        let right = self.items.add(split);
        // The left item keeps its right_origin; changing it would break syncing.
        self.items[left].right = Some(right);
        transaction.merge_structs.push(id);
        if let Some(next) = next {
            self.items[next].left = Some(right);
        } else {
            let item = &self.items[right];
            if let Some(parent_sub) = &item.parent_sub {
                self.types[item.parent_type()].set_entry(parent_sub, right);
            }
        }
        right
    }

    /// Returns the client whose structs must be integrated first; if there is none, the ids of the
    /// struct are resolved.
    pub fn get_missing(&mut self, transaction: &mut Transaction, this: ItemId) -> Option<u32> {
        let item = &self.items[this];
        if item.is_gc() {
            return None;
        }
        let client = item.id.client;
        let origin = item.origin;
        let right_origin = item.right_origin;
        let parent = item.parent;
        if let Some(id) = origin {
            if id.client != client && id.clock >= self.get_state(id.client) {
                return Some(id.client);
            }
        }
        if let Some(id) = right_origin {
            if id.client != client && id.clock >= self.get_state(id.client) {
                return Some(id.client);
            }
        }
        if let Parent::Id(id) = parent {
            if id.client != client && id.clock >= self.get_state(id.client) {
                return Some(id.client);
            }
        }
        // All missing ids are here, now find the items. A neighbour that was collected takes this
        // item with it: without a parent it is integrated as a GC.
        let mut is_collected = false;
        if let Some(id) = origin {
            let left = self.get_item_clean_end(transaction, id);
            if self.items[left].is_gc() {
                is_collected = true;
            } else {
                let last_id = self.items[left].last_id();
                let item = &mut self.items[this];
                item.left = Some(left);
                item.origin = Some(last_id);
            }
        }
        if let Some(id) = right_origin {
            let right = self.get_item_clean_start(transaction, id);
            if self.items[right].is_gc() {
                is_collected = true;
            } else {
                let right_id = self.items[right].id;
                let item = &mut self.items[this];
                item.right = Some(right);
                item.right_origin = Some(right_id);
            }
        }
        if is_collected {
            self.items[this].parent = Parent::None;
            return None;
        }
        match parent {
            Parent::Type(_) => {}
            Parent::Id(id) => {
                // The parent has no type any more when it was deleted and collected.
                let parent_item = self.find(id);
                self.items[this].parent = match self.items[parent_item].content {
                    Content::Type(type_) => Parent::Type(type_),
                    _ => Parent::None,
                };
            }
            Parent::None => {
                let item = &self.items[this];
                if let Some(neighbour) = item.left.or(item.right) {
                    let neighbour = &self.items[neighbour];
                    let parent = neighbour.parent;
                    let parent_sub = neighbour.parent_sub.clone();
                    let item = &mut self.items[this];
                    item.parent = parent;
                    item.parent_sub = parent_sub;
                }
            }
        }
        None
    }

    /// The first item that may conflict with `this`.
    fn first_conflict(&self, this: ItemId, left: Option<ItemId>) -> Option<ItemId> {
        if let Some(left) = left {
            return self.items[left].right;
        }
        let item = &self.items[this];
        let parent = &self.types[item.parent_type()];
        match &item.parent_sub {
            Some(parent_sub) => leftmost(&self.items, parent.entries.get(parent_sub).copied()),
            None => parent.start,
        }
    }

    /// The left neighbour of `this` among the items that were inserted at the same place.
    fn resolve_conflicts(&self, this: ItemId) -> Option<ItemId> {
        let item = &self.items[this];
        let mut left = item.left;
        let mut o = self.first_conflict(this, left);
        let mut conflicting_items = HashSet::new();
        let mut items_before_origin = HashSet::new();
        // Let c in conflicting_items, b in items_before_origin
        // ***{origin}bbbb{this}{c,b}{c,b}{o}***
        // Note that conflicting_items is a subset of items_before_origin
        while let Some(other) = o {
            if o == item.right {
                break;
            }
            items_before_origin.insert(other.key());
            conflicting_items.insert(other.key());
            let other_item = &self.items[other];
            if item.origin == other_item.origin {
                // case 1
                if other_item.id.client < item.id.client {
                    left = o;
                    conflicting_items.clear();
                } else if item.right_origin == other_item.right_origin {
                    // Both have the same integration points: the id decides which comes first.
                    break;
                }
            } else if other_item
                .origin
                .is_some_and(|id| items_before_origin.contains(&self.find(id).key()))
            {
                // case 2
                if !other_item
                    .origin
                    .is_some_and(|id| conflicting_items.contains(&self.find(id).key()))
                {
                    left = o;
                    conflicting_items.clear();
                }
            } else {
                break;
            }
            o = other_item.right;
        }
        left
    }

    pub fn integrate(&mut self, transaction: &mut Transaction, this: ItemId, offset: u32) {
        if offset > 0 {
            let item = &mut self.items[this];
            item.id.clock += offset;
            item.length -= offset;
            if !item.is_gc() {
                let before = Id {
                    client: item.id.client,
                    clock: item.id.clock - 1,
                };
                let left = self.get_item_clean_end(transaction, before);
                let origin = self.items[left].last_id();
                let item = &mut self.items[this];
                item.left = Some(left);
                item.origin = Some(origin);
                item.content = item.content.splice(offset);
            }
        }
        let item = &self.items[this];
        let Parent::Type(parent) = item.parent else {
            // Without a parent, a GC takes the item's place.
            if !item.is_gc() {
                let gc = Struct::gc(item.id, item.length);
                self.release_content(this);
                self.items[this] = gc;
            }
            self.add_struct(this);
            return;
        };
        let has_conflicts = match item.left {
            None => item
                .right
                .is_none_or(|right| self.items[right].left.is_some()),
            Some(left) => self.items[left].right != item.right,
        };
        if has_conflicts {
            let left = self.resolve_conflicts(this);
            self.items[this].left = left;
        }
        // Reconnect left and right, and update the parent's entries or start.
        let left = self.items[this].left;
        let right = self.first_conflict(this, left);
        if let Some(left) = left {
            self.items[left].right = Some(this);
        } else if self.items[this].parent_sub.is_none() {
            self.types[parent].start = Some(this);
        }
        self.items[this].right = right;
        if let Some(right) = right {
            self.items[right].left = Some(this);
        } else if let Some(parent_sub) = &self.items[this].parent_sub {
            // This is the current value of the key; the one before it goes.
            self.types[parent].set_entry(parent_sub, this);
            if let Some(left) = left {
                self.delete_item(transaction, left);
            }
        }
        let item = &self.items[this];
        let is_entry = item.parent_sub.is_some();
        if !is_entry && item.countable() && !item.deleted() {
            self.types[parent].length += item.length;
        }
        self.add_struct(this);
        self.integrate_content(transaction, this);
        transaction.add_changed_type(self, this);
        let is_parent_deleted = self.types[parent]
            .item
            .is_some_and(|item| self.items[item].deleted());
        if is_parent_deleted || is_entry && right.is_some() {
            // The parent is deleted, or this is not the current value of the key.
            self.delete_item(transaction, this);
        }
    }

    fn integrate_content(&mut self, transaction: &mut Transaction, this: ItemId) {
        let item = &mut self.items[this];
        match item.content {
            Content::Deleted(length) => {
                transaction
                    .delete_set
                    .add(item.id.client, item.id.clock, length);
                item.mark_deleted();
            }
            Content::Type(type_) => self.integrate_type(transaction, type_, this),
            Content::Gc | Content::String(_) | Content::Any(_) => {}
        }
    }

    /// Merges `right` into `left` if they are contiguous. The slot of `right` is not freed.
    pub fn merge_structs(&mut self, left: ItemId, right: ItemId) -> bool {
        let (l, r) = (&self.items[left], &self.items[right]);
        if l.is_gc() || r.is_gc() {
            let length = r.length;
            let is_merged = l.is_gc() && r.is_gc();
            if is_merged {
                self.items[left].length += length;
            }
            return is_merged;
        }
        if !(r.origin == Some(l.last_id())
            && l.right == Some(right)
            && l.right_origin == r.right_origin
            && l.id.client == r.id.client
            && l.end() == r.id.clock
            && l.deleted() == r.deleted()
            && l.redone.is_none()
            && r.redone.is_none()
            && l.content.can_merge_with(&r.content))
        {
            return false;
        }
        let (length, info, next) = (r.length, r.info, r.right);
        let content = mem::replace(&mut self.items[right].content, Content::Gc);
        let item = &mut self.items[left];
        item.content.merge_with(content);
        if let Some(search_marker) = &mut self.types[item.parent_type()].search_marker {
            for marker in search_marker {
                if marker.p == right {
                    // right is about to be forgotten
                    marker.p = left;
                    if !item.deleted() && item.countable() {
                        marker.index -= item.length;
                    }
                }
            }
        }
        item.info |= info & KEEP;
        item.right = next;
        item.length += length;
        if let Some(next) = next {
            self.items[next].left = Some(left);
        }
        true
    }

    pub fn delete_item(&mut self, transaction: &mut Transaction, this: ItemId) {
        let item = &mut self.items[this];
        if item.deleted() {
            return;
        }
        if item.countable() && item.parent_sub.is_none() {
            self.types[item.parent_type()].length -= item.length;
        }
        item.mark_deleted();
        transaction
            .delete_set
            .add(item.id.client, item.id.clock, item.length);
        transaction.add_changed_type(self, this);
        if let Content::Type(type_) = self.items[this].content {
            self.delete_type(transaction, type_);
        }
    }

    fn delete_type(&mut self, transaction: &mut Transaction, type_: TypeId) {
        let mut next = self.types[type_].start;
        while let Some(item) = next {
            self.delete_child(transaction, item);
            next = self.items[item].right;
        }
        for item in self.types[type_].last_entries() {
            self.delete_child(transaction, item);
        }
        transaction.changed.remove(&type_.key());
    }

    fn delete_child(&mut self, transaction: &mut Transaction, this: ItemId) {
        let item = &self.items[this];
        if !item.deleted() {
            self.delete_item(transaction, this);
        } else if item.id.clock < transaction.before_clock(item.id.client) {
            // It is deleted already and not in the transaction's delete set, but it is collected with
            // its parent, so it may have to be merged.
            transaction.merge_structs.push(item.id);
        }
    }

    /// Collects a deleted item. With `parent_gcd` a GC takes its place and its slot is freed.
    pub fn gc_item(&mut self, this: ItemId, parent_gcd: bool) {
        let item = &self.items[this];
        assert!(item.deleted(), "only deleted items are collected");
        let (id, length) = (item.id, item.length);
        if let Content::Type(type_) = item.content {
            self.gc_type(type_);
        }
        self.release_content(this);
        if parent_gcd {
            let gc = self.items.add(Struct::gc(id, length));
            self.replace_struct(id, gc);
            self.items.free(this);
        } else {
            self.items[this].content = Content::Deleted(length);
        }
    }

    fn gc_type(&mut self, type_: TypeId) {
        let mut next = self.types[type_].start.take();
        while let Some(item) = next {
            next = self.items[item].right;
            self.gc_item(item, true);
        }
        for last in self.types[type_].last_entries() {
            let mut next = Some(last);
            while let Some(item) = next {
                next = self.items[item].left;
                self.gc_item(item, true);
            }
        }
    }

    /// Drops the content of an item that is about to get another one, or none. No other item refers
    /// to its type any more.
    fn release_content(&mut self, this: ItemId) {
        if let Content::Type(type_) = mem::replace(&mut self.items[this].content, Content::Gc) {
            self.types[type_] = Type::vacant();
            self.types.free(type_);
        }
    }

    /// Frees an item of an update that the store has already.
    pub fn forget_item(&mut self, this: ItemId) {
        self.release_content(this);
        self.items.free(this);
    }

    pub fn write_struct(&self, encoder: &mut Encoder, this: ItemId, offset: u32) {
        let item = &self.items[this];
        if item.is_gc() {
            encoder.write(0);
            encoder.write_var_uint(item.length - offset);
            return;
        }
        let origin = if offset > 0 {
            Some(Id {
                client: item.id.client,
                clock: item.id.clock + offset - 1,
            })
        } else {
            item.origin
        };
        let right_origin = item.right_origin;
        encoder.write(
            item.content.reference()
                | if origin.is_some() { 0x80 } else { 0 }
                | if right_origin.is_some() { 0x40 } else { 0 }
                | if item.parent_sub.is_some() { 0x20 } else { 0 },
        );
        if let Some(origin) = origin {
            encoder.write_id(origin);
        }
        if let Some(right_origin) = right_origin {
            encoder.write_id(right_origin);
        }
        if origin.is_none() && right_origin.is_none() {
            let parent = item.parent_type();
            if let Some(parent_item) = self.types[parent].item {
                encoder.write_parent_info(false);
                encoder.write_id(self.items[parent_item].id);
            } else {
                // a root type: write its key
                encoder.write_parent_info(true);
                encoder.write_var_string(self.find_root_type_key(parent));
            }
            if let Some(parent_sub) = &item.parent_sub {
                encoder.write_var_string(parent_sub);
            }
        }
        item.content.write(self, encoder, offset);
    }

    /// The previous item that is not deleted.
    pub fn prev(&self, item: ItemId) -> Option<ItemId> {
        let mut n = self.items[item].left;
        while let Some(item) = n {
            if !self.items[item].deleted() {
                break;
            }
            n = self.items[item].left;
        }
        n
    }
}

impl Type {
    /// The current items of all keys, collected because the loops over them change the store.
    fn last_entries(&self) -> Vec<ItemId> {
        self.entries.values().copied().collect()
    }

    pub fn set_entry(&mut self, key: &str, item: ItemId) {
        if let Some(entry) = self.entries.get_mut(key) {
            *entry = item;
        } else {
            self.entries.insert(key.into(), item);
        }
    }
}
