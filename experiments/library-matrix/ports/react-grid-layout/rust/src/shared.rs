//! Records that React and the grid compare by reference.

use std::ops::Deref;
use std::rc::Rc;

use mires::{HostBox, JsValue};
use mires_react::DepValue;

/// A shared record with an identity. An `Rc` is not one JS object, so React could not compare its
/// clones with `Object.is`: each record has a JS object of its own, which stands for it in state and
/// dependency lists.
pub struct Shared<T> {
    value: Rc<T>,
    object: HostBox<Rc<T>>,
}

impl<T: 'static> Shared<T> {
    pub fn new(value: T) -> Self {
        let value = Rc::new(value);
        let object = HostBox::new(Rc::clone(&value));
        Self { value, object }
    }

    pub fn as_ptr(&self) -> *const T {
        Rc::as_ptr(&self.value)
    }

    /// The JS object of the record.
    pub fn object(&self) -> JsValue {
        self.object.as_value()
    }

    /// The record of a JS object that `object` returned.
    pub fn from_object(object: JsValue) -> Self {
        let object = HostBox::<Rc<T>>::from_value_unchecked(object);
        let value = object.get_cloned();
        Self { value, object }
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self {
            value: Rc::clone(&self.value),
            object: self.object.clone(),
        }
    }
}

impl<T> Deref for Shared<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

/// The same record, not an equal one.
impl<T> PartialEq for Shared<T> {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.value, &other.value)
    }
}

impl<T: 'static> DepValue for &Shared<T> {
    fn into_dep_value(self) -> JsValue {
        self.object()
    }
}
