//! Records that React compares by reference.

use std::ops::Deref;
use std::rc::Rc;

use mires::{js_obj0, JsValue};

/// A shared record with an identity. React compares store snapshots with `Object.is`, and an `Rc` is
/// not one JS object: each clone is a new one. So every record has a JS object of its own, which
/// stands for it in snapshots and dependency lists.
pub struct Shared<T>(Rc<Record<T>>);

struct Record<T> {
    value: T,
    snapshot: JsValue,
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self(Rc::clone(&self.0))
    }
}

impl<T> Deref for Shared<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0.value
    }
}

impl<T> Shared<T> {
    pub fn new(value: T) -> Self {
        Self(Rc::new(Record {
            value,
            snapshot: js_obj0().as_value(),
        }))
    }

    pub fn is(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    pub fn snapshot(&self) -> JsValue {
        self.0.snapshot
    }
}
