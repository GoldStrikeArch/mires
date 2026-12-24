//! yjs/src/types: AbstractType with its search markers and list and map operations, YText, YArray
//! and YMap. The types live in the store; [`Doc`] has their public operations.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem;

use mires::collections::{HashMap, HashSet};

use crate::arena::Handle;
use crate::content::{Content, ContentString};
use crate::doc::Doc;
use crate::lib0::Decoder;
use crate::store::StructStore;
use crate::structs::{Id, ItemId, Parent, Struct};
use crate::transaction::{ParentSubs, Transaction};
use crate::value::{Element, ElementRef};

pub type TypeId = Handle<Type>;

/// The number the format gives a kind of shared type.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TypeRef {
    Array = 0,
    Map = 1,
    Text = 2,
}

impl TypeRef {
    pub fn read(decoder: &mut Decoder) -> Self {
        match decoder.read_var_uint() {
            0 => Self::Array,
            1 => Self::Map,
            2 => Self::Text,
            _ => panic!("unexpected type"),
        }
    }
}

/// What was put into a type before it is part of the document.
enum Prelim {
    None,
    Array(Vec<Element>),
    Map(HashMap<String, Element>),
}

/// Remembers the index of an item, so that positions near it are found without a walk from the start
/// of the list.
pub struct ArraySearchMarker {
    pub p: ItemId,
    pub index: u32,
    timestamp: u32,
}

const MAX_SEARCH_MARKER: usize = 80;

pub struct Type {
    pub reference: TypeRef,
    /// The item that holds this type; a root type has none.
    pub item: Option<ItemId>,
    pub entries: HashMap<String, ItemId>,
    pub start: Option<ItemId>,
    pub length: u32,
    /// A map has none.
    pub search_marker: Option<Vec<ArraySearchMarker>>,
    prelim: Prelim,
}

impl Type {
    fn new(reference: TypeRef) -> Self {
        Self {
            reference,
            item: None,
            entries: HashMap::new(),
            start: None,
            length: 0,
            search_marker: (reference != TypeRef::Map).then(Vec::new),
            prelim: match reference {
                TypeRef::Array => Prelim::Array(Vec::new()),
                TypeRef::Map => Prelim::Map(HashMap::new()),
                TypeRef::Text => Prelim::None,
            },
        }
    }

    /// Makes a new type a root type, which is part of the document from the start.
    pub fn open(&mut self) {
        self.prelim = Prelim::None;
    }

    /// What a freed slot holds.
    pub fn vacant() -> Self {
        Self {
            prelim: Prelim::None,
            ..Self::new(TypeRef::Map)
        }
    }
}

/// What the observers of a type are told.
#[expect(
    dead_code,
    reason = "Yjs builds the event for every change; this program observes no type"
)]
pub struct YEvent {
    target: TypeId,
    /// The map keys that changed, for a text or a map.
    keys_changed: Option<HashSet<String>>,
    /// Whether the characters of a text changed.
    child_list_changed: bool,
}

/// A position in a text: between two items, with the number of characters before it.
struct ItemTextListPosition {
    left: Option<ItemId>,
    right: Option<ItemId>,
    index: u32,
}

impl StructStore {
    pub fn new_type(&mut self, reference: TypeRef) -> TypeId {
        self.types.add(Type::new(reference))
    }

    pub fn integrate_type(&mut self, transaction: &mut Transaction, type_: TypeId, item: ItemId) {
        self.types[type_].item = Some(item);
        self.integrate_prelim(transaction, type_);
    }

    pub fn integrate_prelim(&mut self, transaction: &mut Transaction, type_: TypeId) {
        match mem::replace(&mut self.types[type_].prelim, Prelim::None) {
            Prelim::None => {}
            Prelim::Array(content) => self.type_list_insert(transaction, type_, 0, content),
            Prelim::Map(entries) => {
                for (key, value) in entries {
                    self.type_map_set(transaction, type_, &key, value);
                }
            }
        }
    }

    fn next_timestamp(&mut self) -> u32 {
        let timestamp = self.search_marker_timestamp;
        self.search_marker_timestamp += 1;
        timestamp
    }

    // Search markers.

    fn overwrite_marker(&mut self, type_: TypeId, marker: usize, p: ItemId, index: u32) {
        let timestamp = self.next_timestamp();
        if let Some(search_marker) = &mut self.types[type_].search_marker {
            let marker = &mut search_marker[marker];
            self.items[marker.p].set_marker(false);
            marker.p = p;
            self.items[p].set_marker(true);
            marker.index = index;
            marker.timestamp = timestamp;
        }
    }

    fn mark_position(&mut self, type_: TypeId, p: ItemId, index: u32) {
        let Some(search_marker) = &mut self.types[type_].search_marker else {
            return;
        };
        if search_marker.len() >= MAX_SEARCH_MARKER {
            // overwrite the oldest marker
            let mut oldest = 0;
            for i in 1..search_marker.len() {
                if search_marker[oldest].timestamp >= search_marker[i].timestamp {
                    oldest = i;
                }
            }
            self.overwrite_marker(type_, oldest, p, index);
        } else {
            self.items[p].set_marker(true);
            search_marker.push(ArraySearchMarker {
                p,
                index,
                timestamp: self.search_marker_timestamp,
            });
            self.search_marker_timestamp += 1;
        }
    }

    /// An item that starts at or before `index`, and its index; `None` for "start from the
    /// beginning".
    fn find_marker(&mut self, type_: TypeId, index: u32) -> Option<(ItemId, u32)> {
        let yarray = &mut self.types[type_];
        let mut p = yarray.start?;
        if index == 0 {
            return None;
        }
        let search_marker = yarray.search_marker.as_mut()?;
        let mut pindex = 0;
        let mut closest = None;
        if !search_marker.is_empty() {
            let mut marker = 0;
            for i in 1..search_marker.len() {
                if index.abs_diff(search_marker[marker].index)
                    >= index.abs_diff(search_marker[i].index)
                {
                    marker = i;
                }
            }
            closest = Some(marker);
            let marker = &mut search_marker[marker];
            p = marker.p;
            pindex = marker.index;
            marker.timestamp = self.search_marker_timestamp;
            self.search_marker_timestamp += 1;
        }
        let marker_index = pindex;
        // iterate to the right if possible
        while pindex < index {
            let item = &self.items[p];
            let Some(right) = item.right else { break };
            if !item.deleted() && item.countable() {
                if index < pindex + item.length {
                    break;
                }
                pindex += item.length;
            }
            p = right;
        }
        // iterate to the left if necessary
        while pindex > index {
            let Some(left) = self.items[p].left else {
                break;
            };
            p = left;
            let item = &self.items[p];
            if !item.deleted() && item.countable() {
                pindex -= item.length;
            }
        }
        // p must not be mergeable with its left neighbour, or the marker would break
        while let Some(left) = self.items[p].left {
            let item = &self.items[left];
            let id = self.items[p].id;
            if item.id.client != id.client || item.end() != id.clock {
                break;
            }
            p = left;
            if !item.deleted() && item.countable() {
                pindex -= item.length;
            }
        }
        let length = self.types[self.items[p].parent_type()].length;
        let adjusted = closest.filter(|_| {
            f64::from(marker_index.abs_diff(pindex)) < f64::from(length) / MAX_SEARCH_MARKER as f64
        });
        if let Some(marker) = adjusted {
            self.overwrite_marker(type_, marker, p, pindex);
        } else {
            self.mark_position(type_, p, pindex);
        }
        Some((p, pindex))
    }

    /// Moves the markers after an insertion (`change` > 0) or a deletion (`change` < 0) at `index`.
    fn update_marker_changes(&mut self, type_: TypeId, index: u32, change: i32) {
        let Some(search_marker) = &mut self.types[type_].search_marker else {
            return;
        };
        let items = &mut self.items;
        for i in (0..search_marker.len()).rev() {
            let m = &mut search_marker[i];
            if change > 0 {
                items[m.p].set_marker(false);
                // go back to an item that counts, so that the positions can be compared
                let mut p = Some(m.p);
                while let Some(item) = p {
                    if !items[item].deleted() && items[item].countable() {
                        break;
                    }
                    p = items[item].left;
                    if let Some(left) = p {
                        let left = &items[left];
                        if !left.deleted() && left.countable() {
                            m.index -= left.length;
                        }
                    }
                }
                let Some(p) = p.filter(|&p| !items[p].marker()) else {
                    // there is no such item, or it has a marker
                    search_marker.remove(i);
                    continue;
                };
                m.p = p;
                items[p].set_marker(true);
            }
            if index < m.index || change > 0 && index == m.index {
                m.index = index.max(m.index.saturating_add_signed(change));
            }
        }
    }

    // Events.

    pub fn call_observers(&mut self, transaction: &mut Transaction) {
        let changed = mem::take(&mut transaction.changed);
        for (_, (type_, subs)) in changed {
            let is_deleted = self.types[type_]
                .item
                .is_some_and(|item| self.items[item].deleted());
            if !is_deleted {
                self.call_observer(transaction, type_, subs);
            }
        }
    }

    fn call_observer(&mut self, transaction: &mut Transaction, type_: TypeId, subs: ParentSubs) {
        let target = &mut self.types[type_];
        if !transaction.local {
            if let Some(search_marker) = &mut target.search_marker {
                search_marker.clear();
            }
        }
        let event = Rc::new(match target.reference {
            TypeRef::Array => YEvent {
                target: type_,
                keys_changed: None,
                child_list_changed: false,
            },
            TypeRef::Map => YEvent {
                target: type_,
                keys_changed: Some(subs.keys),
                child_list_changed: false,
            },
            TypeRef::Text => {
                let mut keys_changed = HashSet::new();
                for key in &subs.keys {
                    keys_changed.insert(String::from(key));
                }
                YEvent {
                    target: type_,
                    keys_changed: Some(keys_changed),
                    child_list_changed: subs.list,
                }
            }
        });
        // callTypeObservers: record the event under this type and all its parents.
        let mut next = Some(type_);
        while let Some(type_) = next {
            let changed_parent_types = &mut transaction.changed_parent_types;
            if let Some(events) = changed_parent_types.get_mut(&type_.key()) {
                events.push(Rc::clone(&event));
            } else {
                changed_parent_types.insert(type_.key(), vec![Rc::clone(&event)]);
            }
            next = self.types[type_]
                .item
                .map(|item| self.items[item].parent_type());
        }
    }

    // The list and map operations of AbstractType.js.

    /// Creates the next item of this client and integrates it.
    fn insert_item(
        &mut self,
        transaction: &mut Transaction,
        parent: TypeId,
        left: Option<ItemId>,
        right: Option<ItemId>,
        parent_sub: Option<Rc<str>>,
        content: Content,
    ) -> ItemId {
        let id = Id {
            client: self.client_id,
            clock: self.get_state(self.client_id),
        };
        let origin = left.map(|left| self.items[left].last_id());
        let right_origin = right.map(|right| self.items[right].id);
        let item = Struct::item(
            id,
            left,
            origin,
            right,
            right_origin,
            Parent::Type(parent),
            parent_sub,
            content,
        );
        let item = self.items.add(item);
        self.integrate(transaction, item, 0);
        item
    }

    pub fn type_list_get(&mut self, type_: TypeId, mut index: u32) -> Option<ElementRef<'_>> {
        let marker = self.find_marker(type_, index);
        let mut n = self.types[type_].start;
        if let Some((p, marker_index)) = marker {
            n = Some(p);
            index -= marker_index;
        }
        while let Some(id) = n {
            let item = &self.items[id];
            if !item.deleted() && item.countable() {
                if index < item.length {
                    return Some(item.content.at(index));
                }
                index -= item.length;
            }
            n = item.right;
        }
        None
    }

    fn type_list_insert_after(
        &mut self,
        transaction: &mut Transaction,
        parent: TypeId,
        reference_item: Option<ItemId>,
        content: Vec<Element>,
    ) {
        let mut left = reference_item;
        let right = match reference_item {
            None => self.types[parent].start,
            Some(item) => self.items[item].right,
        };
        let mut json_content = Vec::new();
        for element in content {
            match element {
                Element::Plain(value) => json_content.push(value),
                Element::Type(type_) => {
                    if !json_content.is_empty() {
                        let packed = Content::Any(mem::take(&mut json_content));
                        left =
                            Some(self.insert_item(transaction, parent, left, right, None, packed));
                    }
                    left = Some(self.insert_item(
                        transaction,
                        parent,
                        left,
                        right,
                        None,
                        Content::Type(type_),
                    ));
                }
            }
        }
        if !json_content.is_empty() {
            self.insert_item(
                transaction,
                parent,
                left,
                right,
                None,
                Content::Any(json_content),
            );
        }
    }

    fn type_list_insert(
        &mut self,
        transaction: &mut Transaction,
        parent: TypeId,
        start_index: u32,
        content: Vec<Element>,
    ) {
        assert!(start_index <= self.types[parent].length, "length exceeded");
        let mut n = None;
        if start_index > 0 {
            let mut index = start_index;
            let marker = self.find_marker(parent, index);
            n = self.types[parent].start;
            if let Some((p, marker_index)) = marker {
                n = Some(p);
                index -= marker_index;
                if index == 0 {
                    // the left item that is not deleted, so that index can decrease
                    n = self.prev(p);
                    if let Some(n) = n {
                        if self.items[n].countable() {
                            index += self.items[n].length;
                        }
                    }
                }
            }
            while let Some(id) = n {
                let item = &self.items[id];
                if !item.deleted() && item.countable() {
                    if index <= item.length {
                        if index < item.length {
                            // insert in between
                            let at = Id {
                                client: item.id.client,
                                clock: item.id.clock + index,
                            };
                            self.get_item_clean_start(transaction, at);
                        }
                        break;
                    }
                    index -= item.length;
                }
                n = item.right;
            }
        }
        self.update_marker_changes(parent, start_index, content.len() as i32);
        self.type_list_insert_after(transaction, parent, n, content);
    }

    fn type_list_delete(
        &mut self,
        transaction: &mut Transaction,
        parent: TypeId,
        start_index: u32,
        start_length: u32,
    ) {
        if start_length == 0 {
            return;
        }
        let mut index = start_index;
        let mut length = start_length;
        let marker = self.find_marker(parent, index);
        let mut n = self.types[parent].start;
        if let Some((p, marker_index)) = marker {
            n = Some(p);
            index -= marker_index;
        }
        // find the first item to delete
        while let Some(id) = n {
            if index == 0 {
                break;
            }
            let item = &self.items[id];
            if !item.deleted() && item.countable() {
                if index < item.length {
                    let at = Id {
                        client: item.id.client,
                        clock: item.id.clock + index,
                    };
                    self.get_item_clean_start(transaction, at);
                }
                index -= self.items[id].length;
            }
            n = self.items[id].right;
        }
        // delete items until done
        while let Some(id) = n {
            if length == 0 {
                break;
            }
            let item = &self.items[id];
            if !item.deleted() {
                if length < item.length {
                    let at = Id {
                        client: item.id.client,
                        clock: item.id.clock + length,
                    };
                    self.get_item_clean_start(transaction, at);
                }
                self.delete_item(transaction, id);
                length -= self.items[id].length;
            }
            n = self.items[id].right;
        }
        assert!(length == 0, "length exceeded");
        self.update_marker_changes(parent, start_index, -(start_length as i32));
    }

    fn type_map_set(
        &mut self,
        transaction: &mut Transaction,
        parent: TypeId,
        key: &str,
        value: Element,
    ) {
        let content = match value {
            Element::Plain(value) => Content::Any(vec![value]),
            Element::Type(type_) => Content::Type(type_),
        };
        let left = self.types[parent].entries.get(key).copied();
        self.insert_item(
            transaction,
            parent,
            left,
            None,
            Some(Rc::from(key)),
            content,
        );
    }

    // The operations of YText.js.

    fn forward(&self, pos: &mut ItemTextListPosition, right: ItemId) {
        let item = &self.items[right];
        if !item.deleted() {
            pos.index += item.length;
        }
        pos.left = Some(right);
        pos.right = item.right;
    }

    fn find_position(
        &mut self,
        transaction: &mut Transaction,
        parent: TypeId,
        index: u32,
    ) -> ItemTextListPosition {
        let mut count = index;
        let mut pos = ItemTextListPosition {
            left: None,
            right: None,
            index: 0,
        };
        if let Some((p, marker_index)) = self.find_marker(parent, index) {
            pos.left = self.items[p].left;
            pos.right = Some(p);
            pos.index = marker_index;
            count -= marker_index;
        } else {
            pos.right = self.types[parent].start;
        }
        while let Some(right) = pos.right {
            if count == 0 {
                break;
            }
            let item = &self.items[right];
            if !item.deleted() {
                if count < item.length {
                    // split right
                    let at = Id {
                        client: item.id.client,
                        clock: item.id.clock + count,
                    };
                    self.get_item_clean_start(transaction, at);
                }
                count -= self.items[right].length;
            }
            self.forward(&mut pos, right);
        }
        pos
    }

    /// The walks of minimizeAttributeChanges and insertNegatedAttributes when no attribute is set:
    /// past the deleted items.
    fn skip_deleted(&self, pos: &mut ItemTextListPosition) {
        while let Some(right) = pos.right {
            if !self.items[right].deleted() {
                break;
            }
            self.forward(pos, right);
        }
    }

    fn insert_text(
        &mut self,
        transaction: &mut Transaction,
        parent: TypeId,
        index: u32,
        text: &str,
    ) {
        let mut pos = self.find_position(transaction, parent, index);
        self.skip_deleted(&mut pos);
        let content = Content::String(ContentString::new(String::from(text)));
        self.update_marker_changes(parent, pos.index, content.len() as i32);
        let item = self.insert_item(transaction, parent, pos.left, pos.right, None, content);
        self.forward(&mut pos, item);
        self.skip_deleted(&mut pos);
    }

    /// Looks for formatting between `start` and the next visible character. This port has no
    /// formatting contents, so it only walks and finds nothing to clean up.
    fn cleanup_formatting_gap(&self, start: ItemId) -> u32 {
        let mut end = Some(start);
        while let Some(id) = end {
            let item = &self.items[id];
            if item.countable() && !item.deleted() {
                break;
            }
            end = item.right;
        }
        let mut cleanups = 0;
        let mut n = Some(start);
        while let Some(id) = n {
            if n == end {
                break;
            }
            let item = &self.items[id];
            if !item.deleted() && !item.countable() {
                cleanups += 1;
            }
            n = item.right;
        }
        cleanups
    }

    fn delete_text(
        &mut self,
        transaction: &mut Transaction,
        parent: TypeId,
        index: u32,
        start_length: u32,
    ) {
        let mut pos = self.find_position(transaction, parent, index);
        let mut length = start_length;
        let start = pos.right;
        while let Some(right) = pos.right {
            if length == 0 {
                break;
            }
            let item = &self.items[right];
            if !item.deleted() {
                if length < item.length {
                    let at = Id {
                        client: item.id.client,
                        clock: item.id.clock + length,
                    };
                    self.get_item_clean_start(transaction, at);
                }
                length -= self.items[right].length;
                self.delete_item(transaction, right);
            }
            self.forward(&mut pos, right);
        }
        if let Some(start) = start {
            assert!(
                self.cleanup_formatting_gap(start) == 0,
                "unexpected formatting"
            );
        }
        self.update_marker_changes(parent, pos.index, length as i32 - start_length as i32);
    }
}

impl Doc {
    // YArray

    pub fn array_insert(&mut self, type_: TypeId, index: u32, content: Vec<Element>) {
        if let Prelim::Array(prelim) = &mut self.store.types[type_].prelim {
            let index = index as usize;
            prelim.splice(index..index, content);
        } else {
            self.operate(|store, transaction| {
                store.type_list_insert(transaction, type_, index, content)
            });
        }
    }

    pub fn array_delete(&mut self, type_: TypeId, index: u32, length: u32) {
        if let Prelim::Array(prelim) = &mut self.store.types[type_].prelim {
            prelim.drain(index as usize..(index + length) as usize);
        } else {
            self.operate(|store, transaction| {
                store.type_list_delete(transaction, type_, index, length)
            });
        }
    }

    pub fn array_get(&mut self, type_: TypeId, index: u32) -> Option<ElementRef<'_>> {
        self.store.type_list_get(type_, index)
    }

    pub fn array_elements(&self, type_: TypeId) -> Vec<ElementRef<'_>> {
        let mut elements = Vec::new();
        let mut n = self.store.types[type_].start;
        while let Some(id) = n {
            let item = &self.store.items[id];
            if item.countable() && !item.deleted() {
                for i in 0..item.length {
                    elements.push(item.content.at(i));
                }
            }
            n = item.right;
        }
        elements
    }

    // YMap

    pub fn map_set(&mut self, type_: TypeId, key: &str, value: Element) {
        if let Prelim::Map(prelim) = &mut self.store.types[type_].prelim {
            prelim.insert(String::from(key), value);
        } else {
            self.operate(|store, transaction| store.type_map_set(transaction, type_, key, value));
        }
    }

    pub fn map_delete(&mut self, type_: TypeId, key: &str) {
        if let Prelim::Map(prelim) = &mut self.store.types[type_].prelim {
            prelim.remove(key);
        } else {
            self.operate(|store, transaction| {
                if let Some(&item) = store.types[type_].entries.get(key) {
                    store.delete_item(transaction, item);
                }
            });
        }
    }

    pub fn map_get(&self, type_: TypeId, key: &str) -> Option<ElementRef<'_>> {
        let item = &self.store.items[*self.store.types[type_].entries.get(key)?];
        (!item.deleted()).then(|| item.content.at(item.length - 1))
    }

    pub fn map_keys(&self, type_: TypeId) -> Vec<&str> {
        let mut keys = Vec::new();
        for (key, &item) in &self.store.types[type_].entries {
            if !self.store.items[item].deleted() {
                keys.push(key);
            }
        }
        keys
    }

    // YText

    pub fn text_insert(&mut self, type_: TypeId, index: u32, text: &str) {
        if !text.is_empty() {
            self.operate(|store, transaction| store.insert_text(transaction, type_, index, text));
        }
    }

    pub fn text_delete(&mut self, type_: TypeId, index: u32, length: u32) {
        if length > 0 {
            self.operate(|store, transaction| store.delete_text(transaction, type_, index, length));
        }
    }

    pub fn text_string(&self, type_: TypeId) -> String {
        let mut string = String::new();
        let mut n = self.store.types[type_].start;
        while let Some(id) = n {
            let item = &self.store.items[id];
            if !item.deleted() {
                if let Content::String(content) = &item.content {
                    string.push_str(&content.text);
                }
            }
            n = item.right;
        }
        string
    }
}
