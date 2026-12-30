// expect: привет
// js: m.read(m.make("привет"))
use mires::{js_export, HostBox, JsFn, JsValue};
use std::cell::RefCell;

type Draft = HostBox<RefCell<String>>;

#[js_export]
pub fn make(s: String) -> JsValue {
    let s = if s.find("::").is_some() {
        String::new()
    } else {
        s
    };
    Draft::new(RefCell::new(s)).as_value()
}

#[js_export]
pub fn read(h: JsValue) -> String {
    Draft::from_value_unchecked(h).with_ref(|c| c.borrow().clone())
}

#[js_export]
pub fn edit(h: JsValue, f: JsFn<(), JsValue>) -> JsValue {
    Draft::from_value_unchecked(h).with_ref(|c| {
        let _g = c.borrow_mut();
        f.call0()
    })
}
