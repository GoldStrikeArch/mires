//! yjs/src/utils/Doc.js

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use mires::collections::HashMap;

use crate::store::StructStore;
use crate::transaction::Transaction;
use crate::types::{TypeId, TypeRef};

/// The arguments of the `update` event: the message and the transaction's origin.
pub type UpdateArgs = (Rc<Vec<u8>>, Option<&'static str>);

/// Receives an event; only `update` has arguments.
pub type Listener = Box<dyn Fn(Option<&UpdateArgs>)>;

pub struct Doc {
    pub store: StructStore,
    pub observers: HashMap<&'static str, Vec<Listener>>,
    /// The current transaction.
    pub transaction: Option<Transaction>,
    /// The finished transactions that are not cleaned up yet.
    pub transaction_cleanups: Vec<Transaction>,
}

impl Doc {
    pub fn new(client_id: u32) -> Self {
        Self {
            store: StructStore::new(client_id),
            observers: HashMap::new(),
            transaction: None,
            transaction_cleanups: Vec::new(),
        }
    }

    pub fn on(&mut self, name: &'static str, listener: Listener) {
        if let Some(listeners) = self.observers.get_mut(name) {
            listeners.push(listener);
        } else {
            self.observers.insert(name, vec![listener]);
        }
    }

    pub fn emit(&self, name: &str, args: Option<UpdateArgs>) {
        if let Some(listeners) = self.observers.get(name) {
            for listener in listeners {
                listener(args.as_ref());
            }
        }
    }

    /// The root type `name`, which is created on its first use.
    pub fn get(&mut self, name: &str, reference: TypeRef) -> TypeId {
        if let Some(&type_) = self.store.share.get(name) {
            assert!(
                self.store.types[type_].reference == reference,
                "the root type has another constructor"
            );
            return type_;
        }
        let type_ = self.store.new_type(reference);
        self.store.share.insert(String::from(name), type_);
        if reference == TypeRef::Array {
            // YArray integrates its (empty) preliminary content in a transaction.
            self.operate(|store, transaction| store.integrate_prelim(transaction, type_));
        } else {
            self.store.types[type_].open();
        }
        type_
    }
}

impl StructStore {
    /// The root type an update names. The program opens every root type before it applies an update.
    pub fn root_type(&self, name: &str) -> TypeId {
        *self.share.get(name).expect("the root type is open")
    }

    pub fn find_root_type_key(&self, type_: TypeId) -> &str {
        self.share
            .iter()
            .find(|&(_, &root)| root == type_)
            .expect("the type is a root type")
            .0
    }
}
