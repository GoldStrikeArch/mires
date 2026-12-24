//! yjs/src/utils/StructStore.js

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use mires::collections::HashMap;

use crate::arena::Arena;
use crate::structs::{Id, ItemId, Struct};
use crate::transaction::Transaction;
use crate::types::{Type, TypeId};

/// The next expected clock of every client.
pub type StateVector = HashMap<u32, u32>;

/// The structs of a document, with the parts of the document that the operations on them use.
pub struct StructStore {
    pub client_id: u32,
    pub items: Arena<Struct>,
    pub types: Arena<Type>,
    /// The root types.
    pub share: HashMap<String, TypeId>,
    /// The position of every client's structs in `lists`. A function that works on the structs of one
    /// client looks this up once, where the original keeps a reference to the array.
    pub clients: HashMap<u32, usize>,
    /// The structs of each client, ordered by clock.
    pub lists: Vec<Vec<ItemId>>,
    /// Orders the uses of the search markers. It is global in Yjs; only markers of the same type are
    /// compared, so one counter per document gives the same order.
    pub search_marker_timestamp: u32,
}

/// Finds the struct that contains `clock` by a binary search whose first pivot is a guess.
pub fn find_index_ss(items: &Arena<Struct>, structs: &[ItemId], clock: u32) -> usize {
    let mut left = 0;
    let mut right = structs.len() - 1;
    let last = &items[structs[right]];
    if last.id.clock == clock {
        return right;
    }
    let mut index = (f64::from(clock) / f64::from(last.end() - 1) * right as f64) as usize;
    while left <= right {
        let mid = &items[structs[index]];
        if mid.id.clock <= clock {
            if clock < mid.end() {
                return index;
            }
            left = index + 1;
        } else {
            right = index - 1;
        }
        index = (left + right) >> 1;
    }
    panic!("no struct has this clock")
}

impl StructStore {
    pub fn new(client_id: u32) -> Self {
        Self {
            client_id,
            items: Arena::new(),
            types: Arena::new(),
            share: HashMap::new(),
            clients: HashMap::new(),
            lists: Vec::new(),
            search_marker_timestamp: 0,
        }
    }

    fn list_end(&self, list: usize) -> u32 {
        self.lists[list]
            .last()
            .map_or(0, |&last| self.items[last].end())
    }

    pub fn get_state_vector(&self) -> StateVector {
        let mut vector = HashMap::new();
        for (&client, &list) in &self.clients {
            vector.insert(client, self.list_end(list));
        }
        vector
    }

    pub fn get_state(&self, client: u32) -> u32 {
        self.clients
            .get(&client)
            .map_or(0, |&list| self.list_end(list))
    }

    /// The list of a client that is known to have structs.
    pub fn list_of(&self, client: u32) -> usize {
        *self.clients.get(&client).expect("the client has structs")
    }

    pub fn find_index(&self, list: usize, clock: u32) -> usize {
        find_index_ss(&self.items, &self.lists[list], clock)
    }

    pub fn add_struct(&mut self, added: ItemId) {
        let id = self.items[added].id;
        if let Some(&list) = self.clients.get(&id.client) {
            assert!(self.list_end(list) == id.clock, "a struct is missing");
            self.lists[list].push(added);
        } else {
            self.clients.insert(id.client, self.lists.len());
            self.lists.push(vec![added]);
        }
    }

    pub fn find(&self, id: Id) -> ItemId {
        let list = self.list_of(id.client);
        self.lists[list][self.find_index(list, id.clock)]
    }

    /// Splits the item at `index` of `list` after `diff` elements.
    pub fn split_at(
        &mut self,
        transaction: &mut Transaction,
        list: usize,
        index: usize,
        diff: u32,
    ) {
        let right = self.split_item(transaction, self.lists[list][index], diff);
        self.lists[list].insert(index + 1, right);
    }

    /// The struct that starts at `id`; an item that only contains it is split.
    pub fn get_item_clean_start(&mut self, transaction: &mut Transaction, id: Id) -> ItemId {
        let list = self.list_of(id.client);
        let index = self.find_index(list, id.clock);
        let found = self.lists[list][index];
        let item = &self.items[found];
        if item.id.clock < id.clock && !item.is_gc() {
            let diff = id.clock - item.id.clock;
            self.split_at(transaction, list, index, diff);
            return self.lists[list][index + 1];
        }
        found
    }

    /// The struct that ends at `id`; an item that only contains it is split.
    pub fn get_item_clean_end(&mut self, transaction: &mut Transaction, id: Id) -> ItemId {
        let list = self.list_of(id.client);
        let index = self.find_index(list, id.clock);
        let found = self.lists[list][index];
        let item = &self.items[found];
        if id.clock != item.end() - 1 && !item.is_gc() {
            let diff = id.clock - item.id.clock + 1;
            self.split_at(transaction, list, index, diff);
        }
        found
    }

    /// Puts `replacement` in the place of the struct that starts at `id`.
    pub fn replace_struct(&mut self, id: Id, replacement: ItemId) {
        let list = self.list_of(id.client);
        let index = self.find_index(list, id.clock);
        self.lists[list][index] = replacement;
    }
}
