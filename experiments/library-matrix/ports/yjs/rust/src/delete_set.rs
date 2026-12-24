//! yjs/src/utils/DeleteSet.js

use alloc::vec;
use alloc::vec::Vec;

use mires::collections::HashMap;

use crate::lib0::{Decoder, Encoder};
use crate::store::StructStore;
use crate::transaction::Transaction;
use crate::updates::descending_clients;

#[derive(Clone, Copy)]
pub struct DeleteItem {
    pub clock: u32,
    pub len: u32,
}

pub struct DeleteSet {
    pub clients: HashMap<u32, Vec<DeleteItem>>,
}

impl DeleteSet {
    pub fn new() -> Self {
        Self {
            clients: HashMap::new(),
        }
    }

    pub fn add(&mut self, client: u32, clock: u32, len: u32) {
        let item = DeleteItem { clock, len };
        if let Some(items) = self.clients.get_mut(&client) {
            items.push(item);
        } else {
            self.clients.insert(client, vec![item]);
        }
    }

    pub fn sort_and_merge(&mut self) {
        for dels in self.clients.values_mut() {
            dels.sort_by_key(|item| item.clock);
            // i is the current item, j the position after the last one that is kept
            let mut j = 1;
            for i in 1..dels.len() {
                let left = dels[j - 1];
                let right = dels[i];
                if left.clock + left.len >= right.clock {
                    let len = left.len.max(right.clock + right.len - left.clock);
                    dels[j - 1] = DeleteItem {
                        clock: left.clock,
                        len,
                    };
                } else {
                    if j < i {
                        dels[j] = right;
                    }
                    j += 1;
                }
            }
            dels.truncate(j);
        }
    }

    /// The ranges of deleted structs of a store.
    pub fn from_struct_store(store: &StructStore) -> Self {
        let mut ds = Self::new();
        for (&client, &list) in &store.clients {
            let structs = &store.lists[list];
            let mut items = Vec::new();
            let mut i = 0;
            while i < structs.len() {
                let item = &store.items[structs[i]];
                if item.deleted() {
                    let mut len = item.length;
                    while i + 1 < structs.len() && store.items[structs[i + 1]].deleted() {
                        i += 1;
                        len += store.items[structs[i]].length;
                    }
                    items.push(DeleteItem {
                        clock: item.id.clock,
                        len,
                    });
                }
                i += 1;
            }
            if !items.is_empty() {
                ds.clients.insert(client, items);
            }
        }
        ds
    }

    pub fn write(&self, encoder: &mut Encoder) {
        encoder.write_var_uint(self.clients.len() as u32);
        // higher client ids first, so that the result is deterministic
        for client in descending_clients(&self.clients) {
            let items = self.clients.get(&client).expect("the client is in the set");
            encoder.write_var_uint(client);
            encoder.write_var_uint(items.len() as u32);
            for item in items {
                encoder.write_var_uint(item.clock);
                encoder.write_var_uint(item.len);
            }
        }
    }
}

/// Deletes what an update says is deleted.
pub fn read_and_apply_delete_set(
    decoder: &mut Decoder,
    transaction: &mut Transaction,
    store: &mut StructStore,
) {
    let num_clients = decoder.read_var_uint();
    for _ in 0..num_clients {
        let client = decoder.read_var_uint();
        let number_of_deletes = decoder.read_var_uint();
        let list = store.list_of(client);
        let state = store.get_state(client);
        for _ in 0..number_of_deletes {
            let clock = decoder.read_var_uint();
            let clock_end = clock + decoder.read_var_uint();
            assert!(
                state >= clock_end,
                "the update deletes structs that are missing"
            );
            let mut index = store.find_index(list, clock);
            // split the first item if necessary
            let item = &store.items[store.lists[list][index]];
            if !item.deleted() && item.id.clock < clock {
                let diff = clock - item.id.clock;
                store.split_at(transaction, list, index, diff);
                index += 1;
            }
            while index < store.lists[list].len() {
                let id = store.lists[list][index];
                let item = &store.items[id];
                if item.id.clock >= clock_end {
                    break;
                }
                if !item.deleted() {
                    if clock_end < item.end() {
                        let diff = clock_end - item.id.clock;
                        store.split_at(transaction, list, index, diff);
                    }
                    store.delete_item(transaction, id);
                }
                index += 1;
            }
        }
    }
}
