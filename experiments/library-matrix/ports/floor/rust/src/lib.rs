//! Floor port (Rust/mires): the boundary alone. `text` is read as a host string (`&str`, copied
//! into the Rust heap as UTF-8) and erased back to a host string.

#![deny(unsafe_code)]

use mires::{js_bindings, js_export, JsValue};

js_bindings! {
    #[js(call = "Reflect.get")]
    fn reflect_get(target: JsValue, key: JsValue) -> JsValue;
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let text: &str = reflect_get(input, JsValue::erase("text")).read();
    JsValue::erase(text)
}
