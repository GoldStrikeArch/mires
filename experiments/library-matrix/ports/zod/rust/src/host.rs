//! The JavaScript values Zod reads and builds, and the host functions it calls on them.

use mires::{js_bindings, JsString, JsValue};

/// A name: a key, an option or a part of a message. The engine owns the text, so nothing copies it.
/// Text from the parsed values stays a `JsString`, which can hold the lone surrogates `str` cannot.
pub type Text = &'static str;

js_bindings! {
    #[js(new = "Object")] pub fn new_object() -> JsValue;
    #[js(new = "Array")] pub fn new_array(length: usize) -> JsValue;
    #[js(call = "Object.assign")] pub fn assign(target: JsValue, source: JsValue) -> JsValue;
    #[js(call = "Array.isArray")] pub fn is_array(value: JsValue) -> bool;
    #[js(call = "Object.keys")] pub fn keys(object: JsValue) -> JsValue;
    #[js(call = "Reflect.ownKeys")] pub fn own_keys(object: JsValue) -> JsValue;
    #[js(call = "Object.getPrototypeOf")] pub fn prototype_of(object: JsValue) -> JsValue;
    #[js(call = "Object.prototype.hasOwnProperty.call")] pub fn has_own(object: JsValue, key: Text) -> bool;
    #[js(call = "Object.prototype.propertyIsEnumerable.call")] pub fn is_enumerable(object: JsValue, key: Text) -> bool;
    #[js(has)] pub fn has(object: JsValue, key: Text) -> bool;
    #[js(index)] pub fn get(object: JsValue, key: Text) -> JsValue;
    #[js(index_set)] pub fn set(object: JsValue, key: Text, value: JsValue);
    #[js(index)] pub fn at(array: JsValue, index: usize) -> JsValue;
    #[js(index_set)] pub fn set_at(array: JsValue, index: usize, value: JsValue);
    #[js(get = "length")] pub fn length(value: JsValue) -> usize;
    #[js(set = "length")] pub fn set_length(array: JsValue, length: usize);
    #[js(method = "push")] pub fn push(array: JsValue, value: JsValue) -> usize;
    #[js(method = "slice")] pub fn slice_from(array: JsValue, start: usize) -> JsValue;
    #[js(method = "indexOf")] pub fn index_of(array: JsValue, value: JsValue) -> i32;

    #[js(call = "String")] pub fn to_text(value: JsValue) -> Text;
    #[js(call = "Number")] pub fn to_number(value: JsValue) -> f64;
    #[js(call = "Math.round")] pub fn round(value: f64) -> f64;
    #[js(call = "JSON.stringify")] pub fn stringify(value: JsValue) -> Text;
    #[js(call = "URL.canParse")] pub fn can_parse_url(text: JsString) -> bool;
    // These two throw on an object that has no primitive value.
    #[js(call = "String", fallible)] pub fn coerce_text(value: JsValue) -> Result<JsValue, JsValue>;
    #[js(call = "Number", fallible)] pub fn coerce_number(value: JsValue) -> Result<JsValue, JsValue>;

    #[js(method = "replace")] pub fn replace(text: JsString, pattern: JsValue, with: Text) -> JsString;
    #[js(method = "includes")] pub fn includes(text: JsString, part: Text) -> bool;
    #[js(method = "startsWith")] pub fn starts_with(text: JsString, prefix: Text) -> bool;
    #[js(method = "endsWith")] pub fn ends_with(text: JsString, suffix: Text) -> bool;
    #[js(method = "split")] pub fn split(text: JsString, separator: Text) -> JsValue;
    // Rust's own versions trim and fold other characters than JavaScript's.
    #[js(method = "trim")] pub fn trim(text: JsString) -> JsString;
    #[js(method = "toLowerCase")] pub fn lower(text: JsString) -> JsString;
    #[js(method = "toUpperCase")] pub fn upper(text: JsString) -> JsString;

    #[js(new = "RegExp")] pub fn regexp(source: Text, flags: Text) -> JsValue;
    #[js(method = "test")] pub fn test(pattern: JsValue, text: JsValue) -> bool;
    #[js(set = "lastIndex")] pub fn set_last_index(pattern: JsValue, index: usize);

    #[js(new = "WeakMap")] pub fn weak_map() -> JsValue;
    #[js(method = "has")] pub fn weak_has(map: JsValue, key: JsValue) -> bool;
    #[js(method = "get")] pub fn weak_get(map: JsValue, key: JsValue) -> usize;
    #[js(method = "set")] pub fn weak_set(map: JsValue, key: JsValue, value: usize) -> JsValue;
    #[js(new = "WeakSet")] pub fn weak_set_of_objects() -> JsValue;
    #[js(method = "add")] pub fn weak_add(set: JsValue, value: JsValue) -> JsValue;
}

pub fn text(value: JsValue) -> Text {
    value.read()
}

pub fn number(value: JsValue) -> f64 {
    value.read()
}

/// `String(number)`.
pub fn number_text(number: f64) -> Text {
    to_text(number.into())
}

pub fn elements(array: JsValue) -> impl Iterator<Item = JsValue> {
    (0..length(array)).map(move |index| at(array, index))
}

/// Zod's `isObject`: an object that is neither `null` nor an array.
pub fn is_object(value: JsValue) -> bool {
    value.is_object() && !is_array(value)
}

/// Zod's `isPlainObject`: not an instance of a class.
pub fn is_plain_object(value: JsValue) -> bool {
    if !is_object(value) {
        return false;
    }
    let constructor = get(value, "constructor");
    if constructor.is_undefined() || !constructor.is_function() {
        return true;
    }
    let prototype = get(constructor, "prototype");
    is_object(prototype) && has_own(prototype, "isPrototypeOf")
}

/// Zod's `shallowClone`, for the values a default can have here.
pub fn shallow_clone(value: JsValue) -> JsValue {
    if is_plain_object(value) {
        assign(new_object(), value)
    } else if is_array(value) {
        slice_from(value, 0)
    } else {
        value
    }
}
