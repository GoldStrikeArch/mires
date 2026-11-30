//! Zero-`serde` JavaScript object, JSON, and structured value encoding/decoding.
//!
//! [`ToJs`] and [`FromJs`] convert Rust values directly to and from native JavaScript values
//! (`Object`, `Array`, `string`, `number`, `boolean`, `null`) without pulling `serde`,
//! `serde_json`, or `core::fmt` into compiled JavaScript bundles.
//!
//! Together with `#[derive(ToJs, FromJs)]`, structs and enums round-trip cleanly across browser
//! `fetch` JSON RPCs, `localStorage`, `history.state`, and island props using serde-compatible
//! JSON shapes.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::{js_bindings, HostHandle, HostValue, JsArray, JsString, JsValue};

/// Error produced when decoding a JavaScript value via [`FromJs`] or parsing/stringifying JSON.
///
/// Field and index path prefixes are assembled without `core::fmt`, keeping browser bundles free
/// of Rust formatting machinery unless the caller formats the error explicitly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsDecodeError {
    message: String,
}

impl JsDecodeError {
    /// Creates a decode error from any string-like message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Returns the human-readable error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Prefixes this error with a struct field or variant name (`"<field>: <msg>"`) without
    /// pulling `core::fmt`.
    #[must_use]
    pub fn with_field(field: &str, err: Self) -> Self {
        let mut out = String::with_capacity(field.len() + 2 + err.message.len());
        out.push_str(field);
        out.push_str(": ");
        out.push_str(&err.message);
        Self { message: out }
    }

    /// Prefixes this error with an array/tuple element index (`"[<index>]: <msg>"`) without
    /// pulling `core::fmt`.
    #[must_use]
    pub fn with_index(index: usize, err: Self) -> Self {
        let mut out = String::with_capacity(24 + err.message.len());
        out.push('[');
        push_usize_decimal(&mut out, index);
        out.push_str("]: ");
        out.push_str(&err.message);
        Self { message: out }
    }

    /// Builds a decode error from an opaque JavaScript exception value (`Error` or string).
    #[must_use]
    pub fn from_js_exception(fallback_prefix: &str, err: JsValue) -> Self {
        let detail = js_exception_message(err);
        if detail.is_empty() {
            return Self::new(fallback_prefix);
        }
        let mut out = String::with_capacity(fallback_prefix.len() + 2 + detail.len());
        out.push_str(fallback_prefix);
        out.push_str(": ");
        out.push_str(&detail);
        Self { message: out }
    }
}

impl fmt::Display for JsDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl core::error::Error for JsDecodeError {}

impl From<String> for JsDecodeError {
    fn from(message: String) -> Self {
        Self { message }
    }
}

impl From<&str> for JsDecodeError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<JsDecodeError> for String {
    fn from(err: JsDecodeError) -> Self {
        err.message
    }
}

/// Extracts a readable message from a thrown JavaScript exception without pulling `core::fmt`.
#[must_use]
pub fn js_exception_message(err: JsValue) -> String {
    if let Ok(s) = err.try_read::<&str>() {
        return s.to_string();
    }
    if err.is_object() {
        let msg = reflect_get(err, "message");
        if let Ok(s) = msg.try_read::<&str>() {
            return s.to_string();
        }
    }
    if err.is_undefined() || err.is_null() {
        return String::new();
    }
    JsString::from_js_value(err).to_rust_string()
}

fn push_usize_decimal(out: &mut String, mut value: usize) {
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    loop {
        digits[len] = b'0' + (value % 10) as u8;
        len += 1;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    while len > 0 {
        len -= 1;
        out.push(digits[len] as char);
    }
}

/// A native JavaScript object (`{}`) handle with safe property operations.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct JsObject {
    #[allow(dead_code, reason = "opaque host handle lowered by backend")]
    handle: HostHandle,
}

impl crate::host::sealed::Sealed for JsObject {}
impl HostValue for JsObject {
    fn accepts(value: JsValue) -> bool {
        value.is_object()
    }
}

impl JsObject {
    /// Creates a fresh empty JavaScript object (`new Object()`).
    #[must_use]
    pub fn new() -> Self {
        object_new()
    }

    /// Reads property `key` (`Reflect.get(obj, key)`), returning `undefined` when absent.
    #[must_use]
    pub fn get(&self, key: &str) -> JsValue {
        reflect_get(self.as_value(), key)
    }

    /// Sets property `key` (`Reflect.set(obj, key, value)`).
    pub fn set(&self, key: &str, value: impl Into<JsValue>) -> bool {
        reflect_set(self.as_value(), key, value.into())
    }

    /// Returns whether `key` exists on this object or its prototype chain (`Reflect.has`).
    #[must_use]
    pub fn has(&self, key: &str) -> bool {
        reflect_has(self.as_value(), key)
    }

    /// Returns whether `key` is an own property on this object (`Object.hasOwn`).
    #[must_use]
    pub fn has_own(&self, key: &str) -> bool {
        object_has_own(self.as_value(), key)
    }

    /// Deletes property `key` (`Reflect.deleteProperty`).
    pub fn delete(&self, key: &str) -> bool {
        reflect_delete(self.as_value(), key)
    }

    /// Returns an array of own enumerable string property names (`Object.keys`).
    #[must_use]
    pub fn keys(&self) -> JsArray<JsValue> {
        object_keys(self.as_value())
    }

    /// Encodes `value` via [`ToJs`] and assigns it to property `key`.
    pub fn set_typed<T: ToJs + ?Sized>(&self, key: &str, value: &T) {
        let _ = self.set(key, value.to_js());
    }

    /// Reads property `key` and decodes it via [`FromJs`].
    ///
    /// # Errors
    ///
    /// Returns a [`JsDecodeError`] prefixed with `key` if decoding fails.
    pub fn get_as<T: FromJs>(&self, key: &str) -> Result<T, JsDecodeError> {
        T::from_js(self.get(key)).map_err(|err| JsDecodeError::with_field(key, err))
    }

    /// Erases this object handle to an opaque [`JsValue`].
    #[must_use]
    pub fn as_value(self) -> JsValue {
        JsValue::erase(self)
    }
}

impl Default for JsObject {
    fn default() -> Self {
        Self::new()
    }
}

impl From<JsObject> for JsValue {
    fn from(value: JsObject) -> Self {
        value.as_value()
    }
}

impl TryFrom<JsValue> for JsObject {
    type Error = JsValue;

    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        value.try_read()
    }
}

/// Parses a JSON string using the JavaScript host's native `JSON.parse`.
///
/// # Errors
///
/// Returns the host `SyntaxError` if `text` is not valid JSON.
pub fn json_parse(text: &str) -> Result<JsValue, JsValue> {
    js_json_parse_str(text)
}

/// Parses a native [`JsString`] using `JSON.parse`.
///
/// # Errors
///
/// Returns the host `SyntaxError` if `text` is not valid JSON.
pub fn json_parse_js(text: JsString) -> Result<JsValue, JsValue> {
    js_json_parse_js(text)
}

/// Serializes any [`JsValue`] using the JavaScript host's native `JSON.stringify`.
///
/// # Errors
///
/// Returns the host exception (for example on circular references or `BigInt`), or `undefined`
/// if `JSON.stringify` produced `undefined` (such as for a bare function or `undefined`).
pub fn json_stringify(value: JsValue) -> Result<JsString, JsValue> {
    let raw = js_json_stringify(value)?;
    raw.try_read::<JsString>()
}

/// Encodes `value` with [`ToJs`] and serializes it to a native [`JsString`] via `JSON.stringify`.
///
/// # Errors
///
/// Returns [`JsDecodeError`] if `JSON.stringify` fails.
pub fn to_json_js<T: ToJs + ?Sized>(value: &T) -> Result<JsString, JsDecodeError> {
    json_stringify(value.to_js())
        .map_err(|err| JsDecodeError::from_js_exception("JSON.stringify failed", err))
}

/// Encodes `value` with [`ToJs`] and serializes it to an owned Rust [`String`] via
/// `JSON.stringify`.
///
/// # Errors
///
/// Returns [`JsDecodeError`] if `JSON.stringify` fails.
pub fn to_json_string<T: ToJs + ?Sized>(value: &T) -> Result<String, JsDecodeError> {
    to_json_js(value).map(JsString::to_rust_string)
}

/// Parses `json` via `JSON.parse` and decodes `T` via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsDecodeError`] if `json` is invalid JSON or does not match `T`'s expected shape.
pub fn from_json_str<T: FromJs>(json: &str) -> Result<T, JsDecodeError> {
    let parsed =
        json_parse(json).map_err(|err| JsDecodeError::from_js_exception("JSON.parse failed", err))?;
    T::from_js(parsed)
}

/// Parses a native [`JsString`] via `JSON.parse` and decodes `T` via [`FromJs`].
///
/// # Errors
///
/// Returns [`JsDecodeError`] if `json` is invalid JSON or does not match `T`'s expected shape.
pub fn from_json_js<T: FromJs>(json: JsString) -> Result<T, JsDecodeError> {
    let parsed = json_parse_js(json)
        .map_err(|err| JsDecodeError::from_js_exception("JSON.parse failed", err))?;
    T::from_js(parsed)
}

/// Encodes a Rust value into a native JavaScript value (`Object`, `Array`, `string`, `number`,
/// `boolean`, `null`) without `serde`.
pub trait ToJs {
    /// Converts `self` into a JavaScript value.
    fn to_js(&self) -> JsValue;
}

/// Decodes a Rust value from a native JavaScript value without `serde`.
pub trait FromJs: Sized {
    /// Decodes `Self` from `value`.
    ///
    /// # Errors
    ///
    /// Returns [`JsDecodeError`] when `value` does not match the expected JS representation.
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError>;
}

impl ToJs for JsValue {
    fn to_js(&self) -> JsValue {
        *self
    }
}

impl FromJs for JsValue {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        Ok(value)
    }
}

impl ToJs for JsString {
    fn to_js(&self) -> JsValue {
        self.as_value()
    }
}

impl FromJs for JsString {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        value
            .try_read::<Self>()
            .map_err(|_| JsDecodeError::new("expected string"))
    }
}

impl ToJs for JsObject {
    fn to_js(&self) -> JsValue {
        self.as_value()
    }
}

impl FromJs for JsObject {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        if !value.is_object() || js_array_is_array(value) {
            return Err(JsDecodeError::new("expected object"));
        }
        value
            .try_read::<Self>()
            .map_err(|_| JsDecodeError::new("expected object"))
    }
}

impl ToJs for JsArray<JsValue> {
    fn to_js(&self) -> JsValue {
        self.as_value()
    }
}

impl FromJs for JsArray<JsValue> {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        Self::try_from(value).map_err(|_| JsDecodeError::new("expected array"))
    }
}

impl ToJs for () {
    fn to_js(&self) -> JsValue {
        JsValue::null()
    }
}

impl FromJs for () {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        if value.is_null() || value.is_undefined() {
            Ok(())
        } else {
            Err(JsDecodeError::new("expected null or undefined"))
        }
    }
}

impl ToJs for bool {
    fn to_js(&self) -> JsValue {
        JsValue::erase(*self)
    }
}

impl FromJs for bool {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        value
            .try_read::<bool>()
            .map_err(|_| JsDecodeError::new("expected boolean"))
    }
}

impl ToJs for char {
    fn to_js(&self) -> JsValue {
        JsString::from_char(*self).as_value()
    }
}

impl FromJs for char {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        let s = value
            .try_read::<&str>()
            .map_err(|_| JsDecodeError::new("expected single-character string"))?;
        let mut chars = s.chars();
        match (chars.next(), chars.next()) {
            (Some(c), None) => Ok(c),
            _ => Err(JsDecodeError::new("expected single-character string")),
        }
    }
}

macro_rules! impl_num_js_codec {
    ($($ty:ty),* $(,)?) => {
        $(
            impl ToJs for $ty {
                fn to_js(&self) -> JsValue {
                    JsValue::erase(*self)
                }
            }

            impl FromJs for $ty {
                fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
                    value
                        .try_read::<$ty>()
                        .map_err(|_| JsDecodeError::new(concat!("expected number for ", stringify!($ty))))
                }
            }
        )*
    };
}

impl_num_js_codec!(i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

/// Encodes `u64` as a JSON-compatible JavaScript `number` (exact for integers up to `2^53 - 1`),
/// avoiding `JSON.stringify` `BigInt` failures. Decoding accepts both JS `number` and `bigint`.
impl ToJs for u64 {
    fn to_js(&self) -> JsValue {
        JsValue::erase(*self as f64)
    }
}

impl FromJs for u64 {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        if let Ok(big) = value.try_read::<u64>() {
            return Ok(big);
        }
        let n = value
            .try_read::<f64>()
            .map_err(|_| JsDecodeError::new("expected number or bigint for u64"))?;
        if !n.is_finite() || n < 0.0 || n > (u64::MAX as f64) || n != js_math_trunc(n) {
            return Err(JsDecodeError::new("expected non-negative integer for u64"));
        }
        Ok(n as u64)
    }
}

/// Encodes `i64` as a JSON-compatible JavaScript `number` (exact for integers within `±(2^53 - 1)`),
/// avoiding `JSON.stringify` `BigInt` failures. Decoding accepts both JS `number` and `bigint`.
impl ToJs for i64 {
    fn to_js(&self) -> JsValue {
        JsValue::erase(*self as f64)
    }
}

impl FromJs for i64 {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        if let Ok(big) = value.try_read::<i64>() {
            return Ok(big);
        }
        let n = value
            .try_read::<f64>()
            .map_err(|_| JsDecodeError::new("expected number or bigint for i64"))?;
        if !n.is_finite()
            || n < (i64::MIN as f64)
            || n > (i64::MAX as f64)
            || n != js_math_trunc(n)
        {
            return Err(JsDecodeError::new("expected integer for i64"));
        }
        Ok(n as i64)
    }
}

impl ToJs for str {
    fn to_js(&self) -> JsValue {
        JsValue::erase(self)
    }
}

impl ToJs for String {
    fn to_js(&self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl FromJs for String {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        value
            .try_read::<&str>()
            .map(str::to_string)
            .map_err(|_| JsDecodeError::new("expected string"))
    }
}

impl<T: ToJs + ?Sized> ToJs for &T {
    fn to_js(&self) -> JsValue {
        (**self).to_js()
    }
}

impl<T: ToJs + ?Sized> ToJs for Box<T> {
    fn to_js(&self) -> JsValue {
        (**self).to_js()
    }
}

impl<T: FromJs> FromJs for Box<T> {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        T::from_js(value).map(Box::new)
    }
}

impl<T: ToJs> ToJs for Option<T> {
    fn to_js(&self) -> JsValue {
        match self {
            Some(v) => v.to_js(),
            None => JsValue::null(),
        }
    }
}

impl<T: FromJs> FromJs for Option<T> {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        if value.is_null() || value.is_undefined() {
            Ok(None)
        } else {
            T::from_js(value).map(Some)
        }
    }
}

impl<T: ToJs> ToJs for [T] {
    fn to_js(&self) -> JsValue {
        let mut arr = JsArray::new();
        for item in self {
            arr.push(item.to_js());
        }
        arr.as_value()
    }
}

impl<T: ToJs> ToJs for Vec<T> {
    fn to_js(&self) -> JsValue {
        self.as_slice().to_js()
    }
}

impl<T: FromJs> FromJs for Vec<T> {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        let arr = JsArray::<JsValue>::try_from(value)
            .map_err(|_| JsDecodeError::new("expected array"))?;
        let len = arr.len();
        let mut out = Vec::with_capacity(len);
        for idx in 0..len {
            let item = T::from_js(arr.get(idx))
                .map_err(|err| JsDecodeError::with_index(idx, err))?;
            out.push(item);
        }
        Ok(out)
    }
}

impl<V: ToJs> ToJs for BTreeMap<String, V> {
    fn to_js(&self) -> JsValue {
        let obj = JsObject::new();
        for (key, value) in self {
            obj.set_typed(key, value);
        }
        obj.as_value()
    }
}

impl<V: FromJs> FromJs for BTreeMap<String, V> {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        let obj = JsObject::from_js(value)?;
        let keys = obj.keys();
        let mut out = BTreeMap::new();
        for idx in 0..keys.len() {
            let key = String::from_js(keys.get(idx))
                .map_err(|err| JsDecodeError::with_index(idx, err))?;
            let val = obj.get_as::<V>(&key)?;
            out.insert(key, val);
        }
        Ok(out)
    }
}

impl<T: ToJs, E: ToJs> ToJs for Result<T, E> {
    fn to_js(&self) -> JsValue {
        let obj = JsObject::new();
        match self {
            Ok(v) => obj.set_typed("Ok", v),
            Err(e) => obj.set_typed("Err", e),
        }
        obj.as_value()
    }
}

impl<T: FromJs, E: FromJs> FromJs for Result<T, E> {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        let obj = JsObject::from_js(value)?;
        if obj.has_own("Ok") {
            return obj.get_as::<T>("Ok").map(Ok);
        }
        if obj.has_own("Err") {
            return obj.get_as::<E>("Err").map(Err);
        }
        Err(JsDecodeError::new(
            "expected `Ok` or `Err` property on Result object",
        ))
    }
}

impl<A: ToJs, B: ToJs> ToJs for (A, B) {
    fn to_js(&self) -> JsValue {
        let mut arr = JsArray::new();
        arr.push(self.0.to_js());
        arr.push(self.1.to_js());
        arr.as_value()
    }
}

impl<A: FromJs, B: FromJs> FromJs for (A, B) {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        let arr = JsArray::<JsValue>::try_from(value)
            .map_err(|_| JsDecodeError::new("expected 2-element tuple array"))?;
        if arr.len() != 2 {
            return Err(JsDecodeError::new("expected 2-element tuple array"));
        }
        let a = A::from_js(arr.get(0)).map_err(|err| JsDecodeError::with_index(0, err))?;
        let b = B::from_js(arr.get(1)).map_err(|err| JsDecodeError::with_index(1, err))?;
        Ok((a, b))
    }
}

impl<A: ToJs, B: ToJs, C: ToJs> ToJs for (A, B, C) {
    fn to_js(&self) -> JsValue {
        let mut arr = JsArray::new();
        arr.push(self.0.to_js());
        arr.push(self.1.to_js());
        arr.push(self.2.to_js());
        arr.as_value()
    }
}

impl<A: FromJs, B: FromJs, C: FromJs> FromJs for (A, B, C) {
    fn from_js(value: JsValue) -> Result<Self, JsDecodeError> {
        let arr = JsArray::<JsValue>::try_from(value)
            .map_err(|_| JsDecodeError::new("expected 3-element tuple array"))?;
        if arr.len() != 3 {
            return Err(JsDecodeError::new("expected 3-element tuple array"));
        }
        let a = A::from_js(arr.get(0)).map_err(|err| JsDecodeError::with_index(0, err))?;
        let b = B::from_js(arr.get(1)).map_err(|err| JsDecodeError::with_index(1, err))?;
        let c = C::from_js(arr.get(2)).map_err(|err| JsDecodeError::with_index(2, err))?;
        Ok((a, b, c))
    }
}

/// Helper used by `#[derive(ToJs)]` to inspect whether a field is `Option::None` when
/// `#[js(skip_serializing_if_none)]` is active.
#[doc(hidden)]
pub trait IsNoneCheck {
    fn __mires_is_none(&self) -> bool;
}

impl<T> IsNoneCheck for Option<T> {
    fn __mires_is_none(&self) -> bool {
        self.is_none()
    }
}

js_bindings! {
    #[js(new = "Object")]
    fn object_new() -> JsObject;

    #[js(call = "Reflect.get")]
    fn reflect_get(target: JsValue, key: &str) -> JsValue;

    #[js(call = "Reflect.set")]
    fn reflect_set(target: JsValue, key: &str, value: JsValue) -> bool;

    #[js(call = "Reflect.has")]
    fn reflect_has(target: JsValue, key: &str) -> bool;

    #[js(call = "Reflect.deleteProperty")]
    fn reflect_delete(target: JsValue, key: &str) -> bool;

    #[js(call = "Object.prototype.hasOwnProperty.call")]
    fn object_has_own(target: JsValue, key: &str) -> bool;

    #[js(call = "Object.keys")]
    fn object_keys(target: JsValue) -> JsArray<JsValue>;

    #[js(call = "Array.isArray")]
    fn js_array_is_array(value: JsValue) -> bool;

    #[js(call = "Math.trunc")]
    fn js_math_trunc(value: f64) -> f64;

    #[js(call = "JSON.parse", fallible)]
    fn js_json_parse_str(text: &str) -> Result<JsValue, JsValue>;

    #[js(call = "JSON.parse", fallible)]
    fn js_json_parse_js(text: JsString) -> Result<JsValue, JsValue>;

    #[js(call = "JSON.stringify", fallible)]
    fn js_json_stringify(value: JsValue) -> Result<JsValue, JsValue>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_error_formats_nested_field_and_index_without_fmt() {
        let leaf = JsDecodeError::new("expected number for u32");
        let indexed = JsDecodeError::with_index(12, leaf);
        assert_eq!(indexed.message(), "[12]: expected number for u32");
        let nested = JsDecodeError::with_field("items", indexed);
        assert_eq!(nested.message(), "items: [12]: expected number for u32");
        assert_eq!(nested.to_string(), "items: [12]: expected number for u32");
        assert_eq!(String::from(nested), "items: [12]: expected number for u32");
    }

    #[test]
    fn decimal_formatter_covers_zero_and_large_values() {
        let mut s = String::new();
        push_usize_decimal(&mut s, 0);
        assert_eq!(s, "0");
        s.clear();
        push_usize_decimal(&mut s, 987_654_321);
        assert_eq!(s, "987654321");
    }
}
