#![forbid(unsafe_code)]
#![expect(
    clippy::empty_loop,
    reason = "the worker compares two diverging calls without observable side effects"
)]

use mires::{js_export, JsValue};
use mires_react::{component, Element};

#[component(no_memo)]
fn Blank() -> Element {
    Element::from_value_unchecked(JsValue::null())
}

#[component(no_memo)]
fn Panic() -> Element {
    panic!("unavailable")
}

#[component(no_memo)]
fn NoReturn() -> Element {
    loop {}
}

fn no_return_control() -> Element {
    loop {}
}

#[js_export]
pub fn inspect(which: u32) -> JsValue {
    match which {
        1 => NoReturn().into_value(),
        2 => no_return_control().into_value(),
        3 => Panic().into_value(),
        _ => Blank().into_value(),
    }
}

#[js_export]
pub fn push_markers(input: JsValue) -> JsValue {
    mires::js!(r#"#{input}.push("before")"#);
    mires::js!(r#"#{input}.push("__mires_react_no_memo_v1")"#);
    mires::js!(r#"#{input}.push("prefix__mires_react_no_memo_v1_suffix")"#);
    mires::js!(r#"#{input}.push("__mires_react_no_memo_v2")"#);
    mires::js!(r#"#{input}.push("after")"#);
    input
}
