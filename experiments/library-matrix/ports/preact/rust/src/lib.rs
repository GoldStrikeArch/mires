//! Preact's renderer and hooks in Rust, with the app and driver of libraries/preact.

#![forbid(unsafe_code)]

mod app;
mod children;
mod component;
mod context;
mod diff;
mod dom;
mod driver;
mod hooks;
mod journal;
mod options;
mod props;
mod random;
mod render;
mod shared;
mod store;
mod table;
mod vnode;
mod widgets;

use mires::{js_bindings, js_export, JsArray, JsError, JsString, JsValue};

use driver::Input;

js_bindings! {
    #[js(index)]
    fn number(input: JsValue, name: &str) -> i32;

    #[js(get = "text")]
    fn text(input: JsValue) -> JsString;

    #[js(get = "script")]
    fn script(input: JsValue) -> JsArray<JsValue>;

    #[js(get = "detail")]
    fn detail(input: JsValue) -> bool;
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsArray<JsValue> {
    let script = script(input);
    let input = Input {
        seed: number(input, "seed"),
        salt: number(input, "salt"),
        rows: number(input, "rows"),
        depth: number(input, "depth"),
        breadth: number(input, "breadth"),
        text: text(input),
        repeat: number(input, "repeat"),
        script: (0..script.len())
            .map(|index| JsString::from_js_value(script.get(index)).to_rust_string())
            .collect(),
        detail: detail(input),
    };
    driver::run(&input).unwrap_or_else(|error| JsError::new(&*error.0).throw())
}
