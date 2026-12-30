#![forbid(unsafe_code)]

use mires::{js_export, HostBox, JsFn, JsString, JsValue};
use std::cell::RefCell;

type Cell = HostBox<RefCell<String>>;

#[js_export]
pub fn make(input: String) -> JsValue {
    assert_ne!(input.as_bytes()[0], 0);
    Cell::new(RefCell::new(input)).as_value()
}

#[js_export]
pub fn read(handle: JsValue) -> JsValue {
    JsFn::<(), JsValue>::new(move || {
        let value = Cell::from_value_unchecked(handle).with_ref(|s| s.borrow().clone());
        JsString::new(&value).as_value()
    })
    .as_value()
}

// Retain a reentrant mutable borrow in the same module so that borrow
// tracking is observable even when the reproducer calls only make and read.
#[js_export]
pub fn hold(handle: JsValue, f: JsFn<(), JsValue>) -> JsValue {
    Cell::from_value_unchecked(handle).with_ref(|s| {
        let _guard = s.borrow_mut();
        f.call0()
    })
}
