//! The deliberately small browser boundary shared by the fingerprint sources.

use mires::{
    callback, invoke, js_bindings, try_host, JsArray, JsObject, JsString, JsValue, Promise,
};

js_bindings! {
    #[js(call = "Object")]
    fn object_constructor_with(value: JsValue) -> JsValue;

    #[js(call = "Reflect.get")]
    pub fn get_key(target: JsValue, key: JsValue) -> JsValue;

    #[js(call = "Reflect.set")]
    fn reflect_set(target: JsValue, key: JsValue, value: JsValue) -> bool;

    #[js(call = "Reflect.has")]
    pub fn has(target: JsValue, key: &str) -> bool;

    #[js(get = "length")]
    pub fn length(value: JsValue) -> usize;

    #[js(index)]
    pub fn index(value: JsValue, index: usize) -> JsValue;

    #[js(call = "Object.keys")]
    pub fn object_keys(target: JsValue) -> JsArray<JsValue>;

    #[js(method = "sort")]
    pub fn sort(values: JsArray<JsValue>);

    #[js(method = "join")]
    pub fn join(values: JsArray<JsValue>, separator: &str) -> JsString;

    #[js(call = "Object.defineProperty")]
    pub fn define_property(target: JsValue, key: &str, descriptor: JsObject);

    #[js(call = "Array.isArray")]
    pub fn is_array(value: JsValue) -> bool;

    #[js(call = "JSON.stringify")]
    pub fn json_stringify(value: JsValue) -> JsValue;

    #[js(call = "JSON.stringify")]
    pub fn json_stringify_with(value: JsValue, replacer: JsValue, space: JsValue) -> JsValue;

    #[js(call = "Promise.all")]
    pub fn promise_all(values: JsArray<JsValue>) -> Promise;

    #[js(call = "Number")]
    pub fn number_value(value: JsValue) -> f64;

    #[js(call = "parseInt")]
    pub fn parse_int(value: JsValue) -> f64;

    #[js(call = "parseFloat")]
    pub fn parse_float(value: JsValue) -> f64;

    #[js(call = "isFinite")]
    pub fn is_finite(value: f64) -> bool;

    #[js(call = "Date.now")]
    pub fn date_now() -> f64;

    pub type RegExp;
    #[js(new = "RegExp")]
    pub fn regexp(pattern: &str, flags: &str) -> RegExp;
    impl RegExp {
        pub fn test(self, value: JsValue) -> bool;
    }

    #[js(call = "matchMedia")]
    pub fn match_media(query: &str) -> JsValue;

    #[js(call = "setTimeout")]
    pub fn set_timeout(callback: JsValue, milliseconds: f64) -> f64;

    #[js(call = "clearTimeout")]
    pub fn clear_timeout(identifier: f64);

    #[js(call = "atob")]
    pub fn decode_base64(value: &str) -> JsValue;

    #[js(new = "Error")]
    fn new_error_raw(message: &str) -> JsValue;

    #[js(global, get = "navigator")]
    pub fn navigator() -> JsValue;

    #[js(global, get = "screen")]
    pub fn screen() -> JsValue;

    #[js(global, get = "globalThis")]
    pub fn global_this() -> JsValue;
}

pub fn window() -> JsValue {
    mires_web::window().as_value()
}

pub fn document() -> JsValue {
    mires_web::document().as_value()
}

#[must_use]
pub fn object() -> JsValue {
    JsObject::new().as_value()
}

/// Reads a property using the host's full JavaScript property semantics.
#[must_use]
pub fn get(target: JsValue, key: &str) -> JsValue {
    get_key(target, JsValue::erase(key))
}

/// Writes an own or inherited JavaScript property.
pub fn set(target: JsValue, key: &str, value: JsValue) {
    let _written = reflect_set(target, JsValue::erase(key), value);
}

/// Writes a computed JavaScript property.
pub fn set_key(target: JsValue, key: JsValue, value: JsValue) {
    let _written = reflect_set(target, key, value);
}

/// Calls a named method with its receiver intact.
#[must_use]
pub fn call(target: JsValue, method: &str, arguments: &[JsValue]) -> JsValue {
    invoke(
        get(object_constructor_with(target), method),
        target,
        arguments,
    )
}

/// Calls a named method while converting a synchronous throw into `Result`.
pub fn try_call(
    target: JsValue,
    method: &'static str,
    arguments: &[JsValue],
) -> Result<JsValue, JsValue> {
    let arguments = arguments.to_vec();
    try_host(move || call(target, method, &arguments))
}

/// Writes an array-like index.
pub fn set_index(value: JsValue, index: usize, item: JsValue) {
    set_key(value, JsValue::erase(index), item);
}

#[must_use]
pub fn string_value(value: JsValue) -> JsValue {
    JsString::from_js_value(value).as_value()
}

/// Tests the exact thenable shape used by FingerprintJS.
#[must_use]
pub fn is_promise(value: JsValue) -> bool {
    value.is_truthy() && get(object_constructor_with(value), "then").is_function()
}

/// Prevents an otherwise-unobserved Promise rejection warning.
#[must_use]
pub fn suppress_unhandled_rejection(value: JsValue) -> JsValue {
    let ignored = callback(JsValue::undefined);
    let _ = call(value, "then", &[JsValue::undefined(), ignored]);
    value
}

/// Creates an ordinary JavaScript `Error` with an optional custom name.
#[must_use]
pub fn new_error(name: &str, message: &str) -> JsValue {
    let error = new_error_raw(message);
    set(error, "name", JsValue::erase(name));
    error
}

/// Converts `None` to JavaScript `undefined`.
#[must_use]
pub fn optional(value: Option<JsValue>) -> JsValue {
    value.unwrap_or_else(JsValue::undefined)
}
