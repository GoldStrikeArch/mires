//! Rust port of the pilot library, compiled to JavaScript by mires.
//!
//! The boundary: `matrix_run` (re-exported as `run` by the builder's facade) receives the corpus input as a host object, reads `text` as a host string
//! (`&str`, converted to the Rust heap's UTF-8) and `top` as a JS number (`f64`, saturated to `usize::MAX`), runs the pure Rust
//! analysis in `pilot`, and hands the resulting `String` back as a host string.

#![deny(unsafe_code)]

extern crate alloc;

mod pilot;

use mires::{js_bindings, js_export, JsValue};

js_bindings! {
    #[js(call = "Reflect.get")]
    fn reflect_get(target: JsValue, key: JsValue) -> JsValue;
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let text = reflect_get(input, JsValue::erase("text"));
    let top = reflect_get(input, JsValue::erase("top")).read::<f64>();
    let top = if top >= usize::MAX as f64 {
        usize::MAX
    } else if top <= 0.0 {
        0
    } else {
        top as usize
    };
    let report = pilot::analyse(text.read::<&str>(), top);
    JsValue::erase(report.as_str())
}
