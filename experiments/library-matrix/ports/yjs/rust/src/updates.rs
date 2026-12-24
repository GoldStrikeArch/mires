//! yjs/src/utils/encoding.js: writing and reading updates and state vectors.

use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cmp::Reverse;

use mires::collections::HashMap;

use crate::content::Content;
use crate::delete_set::{read_and_apply_delete_set, DeleteSet};
use crate::doc::Doc;
use crate::lib0::{Decoder, Encoder};
use crate::store::{StateVector, StructStore};
use crate::structs::{Id, ItemId, Parent, Struct};
use crate::transaction::Transaction;

/// The clients of a map, higher ids first.
pub fn descending_clients<V>(map: &HashMap<u32, V>) -> Vec<u32> {
    let mut clients: Vec<u32> = map.keys().copied().collect();
    clients.sort_by_key(|&client| Reverse(client));
    clients
}

fn write_structs(encoder: &mut Encoder, store: &StructStore, client: u32, clock: u32) {
    let list = store.list_of(client);
    let structs = &store.lists[list];
    let clock = clock.max(store.items[structs[0]].id.clock); // make sure the first id exists
    let start_new_structs = store.find_index(list, clock);
    encoder.write_var_uint((structs.len() - start_new_structs) as u32);
    encoder.write_var_uint(client);
    encoder.write_var_uint(clock);
    let first_struct = structs[start_new_structs];
    store.write_struct(
        encoder,
        first_struct,
        clock - store.items[first_struct].id.clock,
    );
    for &item in &structs[start_new_structs + 1..] {
        store.write_struct(encoder, item, 0);
    }
}

/// Writes every struct that `state_vector` does not have.
pub fn write_clients_structs(
    encoder: &mut Encoder,
    store: &StructStore,
    state_vector: &StateVector,
) {
    let mut sm = HashMap::new();
    for (&client, &clock) in state_vector {
        if store.get_state(client) > clock {
            sm.insert(client, clock);
        }
    }
    for &client in store.get_state_vector().keys() {
        if !state_vector.contains_key(&client) {
            sm.insert(client, 0);
        }
    }
    encoder.write_var_uint(sm.len() as u32);
    // Higher client ids first, which helps the conflict resolution.
    for client in descending_clients(&sm) {
        write_structs(
            encoder,
            store,
            client,
            sm.get(&client).copied().unwrap_or(0),
        );
    }
}

/// The structs an update has for one client, and how many of them have been taken.
struct StructRefs {
    refs: Vec<ItemId>,
    i: usize,
}

impl StructRefs {
    fn next(&mut self) -> Option<ItemId> {
        let item = self.refs.get(self.i).copied();
        self.i += 1;
        item
    }
}

fn read_struct(decoder: &mut Decoder, store: &mut StructStore, id: Id) -> Struct {
    let info = decoder.read_uint8();
    if info & 0x1f == 0 {
        return Struct::gc(id, decoder.read_var_uint());
    }
    let origin = (info & 0x80 != 0).then(|| decoder.read_id());
    let right_origin = (info & 0x40 != 0).then(|| decoder.read_id());
    let mut parent = Parent::None;
    let mut parent_sub = None;
    if info & 0xc0 == 0 {
        // An item without neighbours names its parent: a root type by its key, or an item.
        parent = if decoder.read_parent_info() {
            Parent::Type(store.root_type(&decoder.read_var_string()))
        } else {
            Parent::Id(decoder.read_id())
        };
        if info & 0x20 != 0 {
            parent_sub = Some(Rc::from(decoder.read_var_string()));
        }
    }
    let content = Content::read(store, decoder, info);
    Struct::item(
        id,
        None,
        origin,
        None,
        right_origin,
        parent,
        parent_sub,
        content,
    )
}

fn read_clients_struct_refs(
    decoder: &mut Decoder,
    store: &mut StructStore,
) -> HashMap<u32, StructRefs> {
    let mut client_refs = HashMap::new();
    let num_of_state_updates = decoder.read_var_uint();
    for _ in 0..num_of_state_updates {
        let number_of_structs = decoder.read_var_uint();
        let mut refs = Vec::with_capacity(number_of_structs as usize);
        let client = decoder.read_var_uint();
        let mut clock = decoder.read_var_uint();
        for _ in 0..number_of_structs {
            let item = read_struct(decoder, store, Id { client, clock });
            clock += item.length;
            refs.push(store.items.add(item));
        }
        client_refs.insert(client, StructRefs { refs, i: 0 });
    }
    client_refs
}

/// Integrates the structs of an update in causal order. Yjs keeps structs whose dependencies are
/// missing for later; here every update arrives after the ones it depends on.
fn integrate_structs(
    transaction: &mut Transaction,
    store: &mut StructStore,
    mut clients_struct_refs: HashMap<u32, StructRefs>,
) {
    let mut stack: Vec<ItemId> = Vec::new();
    // Take the higher id first: the lower id will probably not conflict with it.
    let mut ids: Vec<u32> = clients_struct_refs.keys().copied().collect();
    ids.sort_unstable();
    // caching the state because it is used very often
    let mut state: StateVector = HashMap::new();
    while let Some(&target) = ids.last() {
        // the next struct of the highest client that has some left
        let refs = clients_struct_refs
            .get_mut(&target)
            .expect("every id has structs");
        let Some(mut stack_head) = refs.next() else {
            ids.pop();
            continue;
        };
        loop {
            let id = store.items[stack_head].id;
            let local_clock = if let Some(&clock) = state.get(&id.client) {
                clock
            } else {
                let clock = store.get_state(id.client);
                state.insert(id.client, clock);
                clock
            };
            assert!(
                local_clock >= id.clock,
                "an update of the same client is missing"
            );
            let offset = local_clock - id.clock;
            if let Some(missing) = store.get_missing(transaction, stack_head) {
                stack.push(stack_head);
                // take the struct that has to come first
                let refs = clients_struct_refs.get_mut(&missing);
                stack_head = refs
                    .and_then(StructRefs::next)
                    .expect("the update depends on one that is missing");
                continue;
            }
            let end = store.items[stack_head].end();
            if offset == 0 || local_clock < end {
                store.integrate(transaction, stack_head, offset);
                state.insert(id.client, end);
            } else {
                store.forget_item(stack_head);
            }
            match stack.pop() {
                Some(next) => stack_head = next,
                None => break,
            }
        }
    }
}

pub fn apply_update(doc: &mut Doc, update: &[u8], origin: Option<&'static str>) {
    doc.transact(origin, false, |doc| {
        let mut decoder = Decoder::new(update);
        doc.operate(|store, transaction| {
            transaction.local = false;
            let struct_refs = read_clients_struct_refs(&mut decoder, store);
            integrate_structs(transaction, store, struct_refs);
            read_and_apply_delete_set(&mut decoder, transaction, store);
        });
    });
}

fn decode_state_vector(bytes: &[u8]) -> StateVector {
    let mut decoder = Decoder::new(bytes);
    let mut vector = HashMap::new();
    for _ in 0..decoder.read_var_uint() {
        let client = decoder.read_var_uint();
        vector.insert(client, decoder.read_var_uint());
    }
    vector
}

/// What a peer with the encoded state vector does not have.
pub fn encode_state_as_update(doc: &Doc, encoded_target_state_vector: &[u8]) -> Vec<u8> {
    let target = decode_state_vector(encoded_target_state_vector);
    let mut encoder = Encoder::new();
    write_clients_structs(&mut encoder, &doc.store, &target);
    DeleteSet::from_struct_store(&doc.store).write(&mut encoder);
    encoder.into_bytes()
}

/// The whole document.
pub fn encode_state(doc: &Doc) -> Vec<u8> {
    encode_state_as_update(doc, &[0])
}

pub fn encode_state_vector(doc: &Doc) -> Vec<u8> {
    let mut encoder = Encoder::new();
    let vector = doc.store.get_state_vector();
    encoder.write_var_uint(vector.len() as u32);
    for client in descending_clients(&vector) {
        encoder.write_var_uint(client);
        encoder.write_var_uint(vector.get(&client).copied().unwrap_or(0));
    }
    encoder.into_bytes()
}
