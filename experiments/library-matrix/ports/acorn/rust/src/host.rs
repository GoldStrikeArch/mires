//! The host built-ins acorn itself calls.

use mires::{js_bindings, JsArray, JsString, JsValue};

js_bindings! {
    #[js(new = "RegExp", fallible)]
    pub fn new_regexp(pattern: &str, flags: &str) -> Result<JsValue, JsValue>;
    #[js(call = "BigInt")]
    pub fn big_int(literal: &str) -> JsValue;
    #[js(call = "parseInt")]
    pub fn parse_int(text: &str, radix: u32) -> f64;
    #[js(call = "String")]
    pub fn to_string(value: JsValue) -> JsString;
    #[js(call = "String.fromCharCode")]
    fn char_code_string(unit: u32) -> JsValue;
    #[js(method = "join")]
    fn join(array: JsArray<JsValue>, separator: &str) -> JsValue;
}

/// A string with lone surrogates, which a Rust string cannot hold.
pub fn utf16_string(units: &[u16]) -> JsValue {
    let mut chars = JsArray::new();
    for &unit in units {
        chars.push(char_code_string(unit.into()));
    }
    join(chars, "")
}
