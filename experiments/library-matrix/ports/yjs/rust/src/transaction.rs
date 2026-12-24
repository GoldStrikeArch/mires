//! yjs/src/utils/Transaction.js

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use mires::collections::{HashMap, HashSet};

use crate::delete_set::DeleteSet;
use crate::doc::Doc;
use crate::lib0::Encoder;
use crate::store::{StateVector, StructStore};
use crate::structs::{Id, ItemId};
use crate::types::{TypeId, YEvent};
use crate::updates::write_clients_structs;

/// The parts of a type that changed: the list, and the keys of the map.
#[derive(Default)]
pub struct ParentSubs {
    pub list: bool,
    pub keys: HashSet<String>,
}

pub struct Transaction {
    pub delete_set: DeleteSet,
    pub before_state: StateVector,
    pub after_state: StateVector,
    /// The types that changed, by [`Handle::key`](crate::arena::Handle::key), with the parts that
    /// changed.
    pub changed: HashMap<u32, (TypeId, ParentSubs)>,
    /// The events of the changed types, for each of their parents.
    pub changed_parent_types: HashMap<u32, Vec<Rc<YEvent>>>,
    /// The ids of the items to merge; a slot could be reused before the merge.
    pub merge_structs: Vec<Id>,
    pub origin: Option<&'static str>,
    pub local: bool,
}

impl Transaction {
    fn new(store: &StructStore, origin: Option<&'static str>, local: bool) -> Self {
        Self {
            delete_set: DeleteSet::new(),
            before_state: store.get_state_vector(),
            after_state: HashMap::new(),
            changed: HashMap::new(),
            changed_parent_types: HashMap::new(),
            merge_structs: Vec::new(),
            origin,
            local,
        }
    }

    /// The state of `client` before the transaction.
    pub fn before_clock(&self, client: u32) -> u32 {
        self.before_state.get(&client).copied().unwrap_or(0)
    }

    /// Records that `item` changed its parent.
    pub fn add_changed_type(&mut self, store: &StructStore, item: ItemId) {
        let item = &store.items[item];
        let type_ = item.parent_type();
        if let Some(parent_item) = store.types[type_].item {
            let parent_item = &store.items[parent_item];
            if parent_item.id.clock >= self.before_clock(parent_item.id.client)
                || parent_item.deleted()
            {
                return;
            }
        }
        let (_, subs) = self
            .changed
            .entry(type_.key())
            .or_insert_with(|| (type_, ParentSubs::default()));
        match &item.parent_sub {
            None => subs.list = true,
            Some(parent_sub) => {
                if !subs.keys.contains(parent_sub) {
                    subs.keys.insert(String::from(&**parent_sub));
                }
            }
        }
    }

    fn write_update_message(&mut self, encoder: &mut Encoder, store: &StructStore) -> bool {
        let is_changed = !self.delete_set.clients.is_empty()
            || self
                .after_state
                .iter()
                .any(|(client, &clock)| self.before_clock(*client) != clock);
        if is_changed {
            self.delete_set.sort_and_merge();
            write_clients_structs(encoder, store, &self.before_state);
            self.delete_set.write(encoder);
        }
        is_changed
    }
}

impl StructStore {
    /// Merges the struct at `pos` with the ones to its left. Returns how many were merged.
    fn try_to_merge_with_lefts(&mut self, list: usize, pos: usize) -> usize {
        let mut right = self.lists[list][pos];
        let mut i = pos;
        while i > 0 {
            let left = self.lists[list][i - 1];
            if self.items[left].deleted() != self.items[right].deleted()
                || !self.merge_structs(left, right)
            {
                break;
            }
            let item = &self.items[right];
            if let Some(parent_sub) = &item.parent_sub {
                if let Some(entry) = self.types[item.parent_type()].entries.get_mut(parent_sub) {
                    if *entry == right {
                        *entry = left;
                    }
                }
            }
            // Nothing refers to the merged struct any more.
            self.items.free(right);
            right = left;
            i -= 1;
        }
        let merged = pos - i;
        if merged > 0 {
            self.lists[list].drain(pos + 1 - merged..=pos);
        }
        merged
    }

    fn try_gc_delete_set(&mut self, ds: &DeleteSet) {
        for (&client, delete_items) in &ds.clients {
            let list = self.list_of(client);
            for delete_item in delete_items.iter().rev() {
                let end = delete_item.clock + delete_item.len;
                let mut si = self.find_index(list, delete_item.clock);
                while si < self.lists[list].len() {
                    let id = self.lists[list][si];
                    let item = &self.items[id];
                    if item.id.clock >= end {
                        break;
                    }
                    if !item.is_gc() && item.deleted() && !item.keep() {
                        self.gc_item(id, false);
                    }
                    si += 1;
                }
            }
        }
    }

    fn try_merge_delete_set(&mut self, ds: &DeleteSet) {
        // from right to left, so that no merge target is missed
        for (&client, delete_items) in &ds.clients {
            let list = self.list_of(client);
            for delete_item in delete_items.iter().rev() {
                // start with the struct next to the last deleted one
                let last = self.find_index(list, delete_item.clock + delete_item.len - 1);
                let mut si = (self.lists[list].len() - 1).min(1 + last);
                while si > 0 && self.items[self.lists[list][si]].id.clock >= delete_item.clock {
                    si = si.saturating_sub(1 + self.try_to_merge_with_lefts(list, si));
                }
            }
        }
    }

    fn merge_transaction(&mut self, transaction: &Transaction) {
        self.try_gc_delete_set(&transaction.delete_set);
        self.try_merge_delete_set(&transaction.delete_set);
        // merge the new structs of every client
        for (&client, &clock) in &transaction.after_state {
            let before_clock = transaction.before_clock(client);
            if before_clock != clock {
                let list = self.list_of(client);
                let first_change_pos = self.find_index(list, before_clock).max(1);
                let mut pos = self.lists[list].len() - 1;
                while pos >= first_change_pos {
                    // first_change_pos is at least 1, so a stop at 0 ends the loop
                    pos = pos.saturating_sub(1 + self.try_to_merge_with_lefts(list, pos));
                }
            }
        }
        // merge what was split
        for id in transaction.merge_structs.iter().rev() {
            let list = self.list_of(id.client);
            let pos = self.find_index(list, id.clock);
            if pos + 1 < self.lists[list].len() && self.try_to_merge_with_lefts(list, pos + 1) > 1 {
                continue; // two were merged, the next check is not needed
            }
            if pos > 0 {
                self.try_to_merge_with_lefts(list, pos);
            }
        }
    }
}

impl Doc {
    /// Runs `f` in the current transaction, or in a new one, which is cleaned up and broadcast when
    /// `f` returns. `f` gets the document, so it can call every operation, which then finds the
    /// transaction in the document.
    pub fn transact(
        &mut self,
        origin: Option<&'static str>,
        local: bool,
        f: impl FnOnce(&mut Self),
    ) {
        let initial_call = self.transaction.is_none();
        if initial_call {
            self.transaction = Some(Transaction::new(&self.store, origin, local));
            if self.transaction_cleanups.is_empty() {
                self.emit("beforeAllTransactions", None);
            }
            self.emit("beforeTransaction", None);
        }
        f(self);
        if initial_call {
            let transaction = self
                .transaction
                .take()
                .expect("the outermost call ends the transaction");
            self.transaction_cleanups.push(transaction);
            self.cleanup_transactions();
        }
    }

    /// Like [`transact`](Self::transact), for the operations of the library: `f` gets the store and
    /// the transaction, which is moved out of the document meanwhile.
    pub fn operate(&mut self, f: impl FnOnce(&mut StructStore, &mut Transaction)) {
        self.transact(None, true, |doc| {
            let mut transaction = doc
                .transaction
                .take()
                .expect("transact starts a transaction");
            f(&mut doc.store, &mut transaction);
            doc.transaction = Some(transaction);
        });
    }

    fn cleanup_transactions(&mut self) {
        let transactions = core::mem::replace(&mut self.transaction_cleanups, vec![]);
        for mut transaction in transactions {
            transaction.delete_set.sort_and_merge();
            transaction.after_state = self.store.get_state_vector();
            self.emit("beforeObserverCalls", None);
            self.store.call_observers(&mut transaction);
            self.emit("afterTransaction", None);
            // Replace deleted contents; this is where content is really removed.
            self.store.merge_transaction(&transaction);
            let own_client = self.store.client_id;
            let own_clock = transaction
                .after_state
                .get(&own_client)
                .copied()
                .unwrap_or(0);
            assert!(
                transaction.local || own_clock == transaction.before_clock(own_client),
                "another client uses this client id"
            );
            self.emit("afterTransactionCleanup", None);
            if self.observers.contains_key("update") {
                let mut encoder = Encoder::new();
                if transaction.write_update_message(&mut encoder, &self.store) {
                    self.emit(
                        "update",
                        Some((Rc::new(encoder.into_bytes()), transaction.origin)),
                    );
                }
            }
        }
        self.emit("afterAllTransactions", None);
    }
}
