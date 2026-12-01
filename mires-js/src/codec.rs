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

    /// Wraps a [`JsValue`] as a [`JsObject`] without performing a runtime type check.
    #[must_use]
    pub fn from_value_unchecked(value: JsValue) -> Self {
        Self {
            handle: HostHandle::from_value(value),
        }
    }

    /// Defines an enumerable, configurable reactive getter property on this object
    /// (`Object.defineProperty(self, key, { get, enumerable: true, configurable: true })`).
    ///
    /// Ideal for constructing reactive props objects (such as SolidJS component props) without
    /// eagerly evaluating signals.
    pub fn define_getter<T: HostValue, F: crate::IntoJsCallback<(), T>>(
        &self,
        key: &str,
        getter: F,
    ) {
        let descriptor = Self::new();
        let _ = descriptor.set("get", crate::callback::<(), T, F>(getter));
        let _ = descriptor.set("enumerable", JsValue::erase(true));
        let _ = descriptor.set("configurable", JsValue::erase(true));
        object_define_property(self.as_value(), key, descriptor.as_value());
    }

    /// Sets property `key` to `value` and returns `self` for fluent builder chaining.
    #[must_use]
    pub fn with_prop(self, key: &str, value: JsValue) -> Self {
        let _ = self.set(key, value);
        self
    }

    /// Defines a reactive getter for property `key` and returns `self` for fluent builder chaining.
    #[must_use]
    pub fn with_getter<T: HostValue, F: crate::IntoJsCallback<(), T>>(
        self,
        key: &str,
        getter: F,
    ) -> Self {
        self.define_getter(key, getter);
        self
    }

    /// Erases this object handle to an opaque [`JsValue`].
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.handle.as_value()
    }

    /// Erases a typed [`JsArray<T>`] handle to an opaque [`JsValue`] for `#[js_interface]`
    /// builders and setters without requiring `JsArray<T>: HostValue`.
    #[doc(hidden)]
    #[must_use]
    pub fn __erase_array<T>(array: JsArray<T>) -> JsValue {
        #[cfg(mires)]
        {
            #[allow(
                unsafe_code,
                reason = "host marker link_section lowered by rustc_codegen_js"
            )]
            #[unsafe(link_section = "rcgjs.host.erase")]
            #[inline(never)]
            fn host_erase_array<T>(value: JsArray<T>) -> JsValue {
                let _ = value;
                unreachable!("mires-js array erase marker is only available on the mires JS target")
            }
            host_erase_array(array)
        }
        #[cfg(not(mires))]
        {
            let _ = array;
            unreachable!("mires-js array erase marker is only available on the mires JS target")
        }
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
    let parsed = json_parse(json)
        .map_err(|err| JsDecodeError::from_js_exception("JSON.parse failed", err))?;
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
        if !n.is_finite() || n < (i64::MIN as f64) || n > (i64::MAX as f64) || n != js_math_trunc(n)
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
            let item =
                T::from_js(arr.get(idx)).map_err(|err| JsDecodeError::with_index(idx, err))?;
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

    #[js(call = "Object.defineProperty")]
    fn object_define_property(target: JsValue, key: &str, descriptor: JsValue);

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

    #[forbid(unsafe_code)]
    mod forbid_unsafe_js_interface_and_getters {
        use alloc::string::String;

        use crate::{
            DisposableCallback, HostBox, HostHandle, HostValue, JsArray, JsFn, JsObject, JsString,
            JsValue, TypedPromise,
        };

        #[crate::js_interface(rename_all = "camelCase", crate = crate)]
        pub struct CounterProps {
            /// Initial counter value.
            pub initial_count: i32,
            pub label: Option<JsString>,
            pub on_change: JsFn<(i32,), ()>,
            #[js(rename = "data-id")]
            pub data_id: JsString,
            #[js(mutable)]
            pub count: i32,
            #[js(readonly)]
            pub id: JsString,
            #[js(mutable, rename = "aria-label")]
            pub aria_label: Option<JsString>,
            #[js(mutable, rename = "data-step")]
            pub data_step: i32,
            pub on_reset: Option<JsFn<(), ()>>,
            pub r#type: JsString,
        }

        #[crate::js_interface(ts = "MutableConfig", rename_all = "camelCase", mutable, crate = crate)]
        #[repr(transparent)]
        #[derive(Clone, Copy)]
        pub struct MutableConfig {
            pub max_items: u32,
            #[js(readonly)]
            pub fixed_tag: JsString,
            pub note: Option<JsString>,
        }

        #[test]
        fn js_object_getters_and_js_interface_compile_and_round_trip_under_forbid_unsafe() {
            fn assert_host_value<T: HostValue + Copy + Clone>() {}
            assert_host_value::<JsObject>();
            assert_host_value::<CounterProps>();
            assert_host_value::<MutableConfig>();

            assert_eq!(
                core::mem::size_of::<CounterProps>(),
                core::mem::size_of::<HostHandle>()
            );
            assert_eq!(
                core::mem::size_of::<MutableConfig>(),
                core::mem::size_of::<HostHandle>()
            );

            assert_eq!(
                CounterProps::__MIRES_TS_TYPE,
                r#"{ readonly initialCount: number; readonly label?: string; readonly onChange: (arg0: number) => void; readonly "data-id": string; count: number; readonly id: string; "aria-label"?: string; "data-step": number; readonly onReset?: () => void; readonly type: string }"#
            );
            assert_eq!(MutableConfig::__MIRES_TS_TYPE, "MutableConfig");

            // Handle round-trip on native host tests (zero-copy transparent representation).
            let raw = JsValue::from_raw(42);
            let props = CounterProps::from_value_unchecked(raw);
            assert_eq!(props.as_value().raw(), 42);
            assert_eq!(JsValue::from(props).raw(), 42);
            assert_eq!(props.as_object().as_value().raw(), 42);

            let obj = JsObject::from_value_unchecked(raw);
            assert_eq!(obj.as_value().raw(), 42);

            // Compile-time type check for `JsObject::{define_getter, with_prop, with_getter}`
            // and `#[js_interface]` lazy getters, setters, and getter-capable builders.
            fn check_reactive_surfaces(props: CounterProps, config: MutableConfig) {
                let obj = JsObject::new()
                    .with_prop("static", JsValue::erase(1_i32))
                    .with_getter("count", || 7_i32);
                obj.define_getter("title", || JsString::new("hello"));

                let _n: i32 = props.initial_count();
                let _lbl: Option<JsString> = props.label();
                let _cb: JsFn<(i32,), ()> = props.on_change();
                let _did: JsString = props.data_id();
                let _cur: i32 = props.count();
                let _id: JsString = props.id();
                let _aria: Option<JsString> = props.aria_label();
                let _step: i32 = props.data_step();
                let _reset: Option<JsFn<(), ()>> = props.on_reset();
                let _ty: JsString = props.r#type();
                props.set_count(99);
                props.set_aria_label(Some(JsString::new("counter")));
                props.set_aria_label(None);
                props.set_data_step(5);

                let _built: CounterProps = CounterProps::builder()
                    .initial_count(1)
                    .initial_count_getter(|| 2_i32)
                    .label(Some(JsString::new("hi")))
                    .label_getter(|| None)
                    .on_change(JsFn::new(|_next: i32| {}))
                    .on_change_getter(|| JsFn::new(|_next: i32| {}))
                    .data_id(JsString::new("c-1"))
                    .data_id_getter(|| JsString::new("c-2"))
                    .count(0)
                    .count_getter(|| 3_i32)
                    .id(JsString::new("id-1"))
                    .aria_label(None)
                    .aria_label_getter(|| Some(JsString::new("live")))
                    .data_step(1)
                    .data_step_getter(|| 2_i32)
                    .on_reset(Some(JsFn::new(|| {})))
                    .on_reset_getter(|| None)
                    .r#type(JsString::new("button"))
                    .type_getter(|| JsString::new("submit"))
                    .build();

                let _max: u32 = config.max_items();
                config.set_max_items(10);
                let _tag: JsString = config.fixed_tag();
                let _note: Option<JsString> = config.note();
                config.set_note(None);

                let _cfg: MutableConfig = MutableConfigBuilder::default()
                    .max_items_getter(|| 5_u32)
                    .fixed_tag(JsString::new("v1"))
                    .note_getter(|| Some(JsString::new("ok")))
                    .build();
            }
            let _keep: fn(CounterProps, MutableConfig) = check_reactive_surfaces;
        }

        #[test]
        #[should_panic(expected = "is only available on the mires JS target")]
        fn js_object_define_getter_panics_cleanly_on_host() {
            let obj = JsObject::from_value_unchecked(JsValue::from_raw(1));
            obj.define_getter("count", || 1_i32);
        }

        #[test]
        #[should_panic(
            expected = "mires JS interface property 'CounterProps.initialCount' is only available on the mires JS target"
        )]
        fn js_interface_getter_panics_cleanly_on_host() {
            let props = CounterProps::from_value_unchecked(JsValue::from_raw(1));
            let _ = props.initial_count();
        }

        #[test]
        fn js_interface_works_inside_function_scope() {
            #[crate::js_interface(rename_all = "camelCase", crate = crate)]
            struct LocalProps {
                item_count: i32,
            }

            assert_eq!(
                LocalProps::__MIRES_TS_TYPE,
                "{ readonly itemCount: number }"
            );
            let local = LocalProps::from_value_unchecked(JsValue::from_raw(9));
            assert_eq!(local.as_value().raw(), 9);
            let _check: fn(&LocalProps) -> i32 = LocalProps::item_count;
            let _builder_check: fn() -> LocalPropsBuilder = LocalProps::builder;
        }

        struct NonCopyModel {
            #[allow(dead_code, reason = "exercises non-Copy generic type parameter")]
            title: String,
        }

        #[crate::js_interface(rename_all = "camelCase", crate = crate)]
        pub struct BaseProps {
            pub id: JsString,
        }

        #[crate::js_interface(rename_all = "camelCase", crate = crate)]
        pub struct TagProps {
            pub tag_name: JsString,
        }

        #[crate::js_interface(rename_all = "camelCase", crate = crate)]
        pub struct ListProps<T> {
            pub items: JsArray<T>,
            pub on_select: JsFn<(T,), ()>,
            #[js(mutable)]
            pub selected: Option<T>,
            pub label: JsString,
            pub boxed: HostBox<T>,
            pub extra: JsObject,
            #[js(mutable)]
            pub on_dispose: DisposableCallback<(i32,), ()>,
            pub pending: TypedPromise<T>,
        }

        #[crate::js_interface(extends = BaseProps, rename_all = "camelCase", crate = crate)]
        pub struct ExtendedProps<T> {
            pub items: JsArray<T>,
            pub active: Option<T>,
            pub state: Option<HostBox<T>>,
            pub cleanup: Option<DisposableCallback<(T,), ()>>,
        }

        #[crate::js_interface(extends = ListProps<T>, rename_all = "camelCase", crate = crate)]
        pub struct FilterListProps<T> {
            pub query: JsString,
        }

        #[crate::js_interface(extends(BaseProps, TagProps), crate = crate)]
        pub struct CombinedEmptyProps {}

        #[crate::js_interface(rename_all = "camelCase", mutable, crate = crate)]
        pub struct MapProps<K, V>
        where
            K: 'static,
        {
            pub keys: JsArray<K>,
            pub values: JsArray<V>,
            pub on_pair: JsFn<(K, V), bool>,
            pub active_val: Option<V>,
        }

        #[crate::js_interface(crate = crate)]
        pub struct AccessorProps<T: HostValue> {
            pub current: T,
        }

        #[test]
        fn generic_and_extended_js_interfaces_compile_and_round_trip_under_forbid_unsafe() {
            fn assert_copy_host_value<T: HostValue + Copy + Clone>() {}
            // Generic `#[js_interface]` must be `Copy + Clone + HostValue` even when `T` is neither
            // `Copy` nor `HostValue`.
            assert_copy_host_value::<BaseProps>();
            assert_copy_host_value::<ListProps<i32>>();
            assert_copy_host_value::<ListProps<NonCopyModel>>();
            assert_copy_host_value::<ExtendedProps<NonCopyModel>>();
            assert_copy_host_value::<FilterListProps<NonCopyModel>>();
            assert_copy_host_value::<CombinedEmptyProps>();
            assert_copy_host_value::<MapProps<JsString, NonCopyModel>>();
            assert_copy_host_value::<AccessorProps<i32>>();

            assert_eq!(
                core::mem::size_of::<ListProps<NonCopyModel>>(),
                core::mem::size_of::<HostHandle>()
            );
            assert_eq!(
                core::mem::size_of::<ExtendedProps<NonCopyModel>>(),
                core::mem::size_of::<HostHandle>()
            );
            assert_eq!(
                core::mem::size_of::<MapProps<JsString, NonCopyModel>>(),
                core::mem::size_of::<HostHandle>()
            );

            assert_eq!(
                ListProps::<i32>::__MIRES_TS_TYPE,
                concat!(
                    "{ ",
                    "readonly items: T[]; ",
                    "readonly onSelect: (arg0: T) => void; ",
                    "selected?: T; ",
                    "readonly label: string; ",
                    "readonly boxed: HostBox<T>; ",
                    "readonly extra: Record<string, unknown>; ",
                    "onDispose: ((arg0: number) => void) & { dispose(): void }; ",
                    "readonly pending: Promise<T>",
                    " }"
                )
            );
            assert_eq!(
                ExtendedProps::<NonCopyModel>::__MIRES_TS_TYPE,
                "BaseProps & { readonly items: T[]; readonly active?: T; readonly state?: HostBox<T>; readonly cleanup?: ((arg0: T) => void) & { dispose(): void } }"
            );
            assert_eq!(
                FilterListProps::<i32>::__MIRES_TS_TYPE,
                "ListProps<T> & { readonly query: string }"
            );
            assert_eq!(CombinedEmptyProps::__MIRES_TS_TYPE, "BaseProps & TagProps");
            assert_eq!(
                MapProps::<JsString, i32>::__MIRES_TS_TYPE,
                "{ keys: K[]; values: V[]; onPair: (arg0: K, arg1: V) => boolean; activeVal?: V }"
            );
            assert_eq!(
                AccessorProps::<i32>::__MIRES_TS_TYPE,
                "{ readonly current: T }"
            );

            // Handle round-trip and zero-cost `From` upcasts on native host tests.
            let raw = JsValue::from_raw(77);
            let ext = ExtendedProps::<NonCopyModel>::from_value_unchecked(raw);
            let ext_copy = ext;
            assert_eq!(ext.as_value().raw(), 77);
            assert_eq!(ext_copy.as_value().raw(), 77);
            assert_eq!(JsValue::from(ext).raw(), 77);
            assert_eq!(JsObject::from(ext).as_value().raw(), 77);

            let base: BaseProps = BaseProps::from(ext);
            assert_eq!(base.as_value().raw(), 77);

            let filtered = FilterListProps::<NonCopyModel>::from_value_unchecked(raw);
            let list: ListProps<NonCopyModel> = ListProps::from(filtered);
            assert_eq!(list.as_value().raw(), 77);

            let combined = CombinedEmptyProps::from_value_unchecked(raw);
            assert_eq!(BaseProps::from(combined).as_value().raw(), 77);
            assert_eq!(TagProps::from(combined).as_value().raw(), 77);

            // Compile-time type check of generic getters, setters, and builders (both with
            // `T: HostValue` and with non-`Copy` / non-`HostValue` `T`).
            fn check_generic_surfaces(
                list_i32: ListProps<i32>,
                list_non_copy: ListProps<NonCopyModel>,
                ext_i32: ExtendedProps<i32>,
                map: MapProps<JsString, i32>,
                acc: AccessorProps<i32>,
            ) {
                let items_i32: JsArray<i32> = list_i32.items();
                let cb_i32: JsFn<(i32,), ()> = list_i32.on_select();
                let _sel: Option<i32> = list_i32.selected();
                list_i32.set_selected(Some(7));
                list_i32.set_selected(None);
                let boxed_i32: HostBox<i32> = list_i32.boxed();
                let extra: JsObject = list_i32.extra();
                let disp: DisposableCallback<(i32,), ()> = list_i32.on_dispose();
                list_i32.set_on_dispose(disp);
                let pending_i32: TypedPromise<i32> = list_i32.pending();

                let _built_i32: ListProps<i32> = ListProps::<i32>::builder()
                    .items(items_i32)
                    .items_getter(move || items_i32)
                    .on_select(cb_i32)
                    .on_select_getter(move || cb_i32)
                    .selected(Some(3))
                    .selected_getter(|| Some(4))
                    .label(JsString::new("nums"))
                    .boxed(boxed_i32)
                    .boxed_getter(|| HostBox::new(11))
                    .extra(extra)
                    .extra_getter(move || extra)
                    .on_dispose(DisposableCallback::new(|_n: i32| {}))
                    .on_dispose_getter(|| DisposableCallback::new(|_n: i32| {}))
                    .pending(pending_i32)
                    .pending_getter(move || pending_i32)
                    .build();

                // Non-Copy / non-HostValue `T` still supports `JsArray<T>`, `JsFn<(T,), ()>`,
                // `HostBox<T>`, `TypedPromise<T>`, `JsObject`, and `DisposableCallback`!
                let nc_items: JsArray<NonCopyModel> = list_non_copy.items();
                let nc_cb: JsFn<(NonCopyModel,), ()> = list_non_copy.on_select();
                let nc_box: HostBox<NonCopyModel> = list_non_copy.boxed();
                let nc_prom: TypedPromise<NonCopyModel> = list_non_copy.pending();
                let _nc_sel: Option<NonCopyModel> = list_non_copy.selected();
                let _built_nc: ListProps<NonCopyModel> =
                    ListPropsBuilder::<NonCopyModel>::default()
                        .items(nc_items)
                        .items_getter(move || nc_items)
                        .on_select(nc_cb)
                        .label(JsString::new("models"))
                        .boxed(nc_box)
                        .boxed_getter(|| {
                            HostBox::new(NonCopyModel {
                                title: String::from("a"),
                            })
                        })
                        .extra(extra)
                        .pending(nc_prom)
                        .build();

                let _ext_items: JsArray<i32> = ext_i32.items();
                let _ext_active: Option<i32> = ext_i32.active();
                let _ext_state: Option<HostBox<i32>> = ext_i32.state();
                let _ext_cleanup: Option<DisposableCallback<(i32,), ()>> = ext_i32.cleanup();
                let _built_ext: ExtendedProps<i32> = ExtendedProps::<i32>::builder()
                    .items(items_i32)
                    .active(Some(1))
                    .active_getter(|| None)
                    .state(Some(HostBox::new(2)))
                    .state_getter(|| None)
                    .cleanup(Some(DisposableCallback::new(|_x: i32| {})))
                    .cleanup_getter(|| None)
                    .build();

                let keys: JsArray<JsString> = map.keys();
                let vals: JsArray<i32> = map.values();
                map.set_keys(keys);
                map.set_values(vals);
                map.set_active_val(Some(9));
                let _built_map: MapProps<JsString, i32> = MapProps::builder()
                    .keys(keys)
                    .values(vals)
                    .active_val(None)
                    .build();

                let _cur: i32 = acc.current();
                let _built_acc: AccessorProps<i32> = AccessorProps::builder()
                    .current(5)
                    .current_getter(|| 6)
                    .build();
            }
            let _keep = check_generic_surfaces;
        }

        #[crate::js_interface(rename_all = "camelCase", crate = crate)]
        #[derive(Clone, Copy)]
        pub struct DerivedGenericProps<T> {
            pub value: T,
        }

        #[crate::js_interface(extends = JsObject, crate = crate)]
        pub struct DynamicExtProps {
            pub tag: JsString,
        }

        #[crate::js_interface(crate = crate)]
        pub struct DefaultedProps<T = JsValue> {
            pub item: Option<T>,
        }

        #[test]
        fn generic_derive_default_param_and_extends_js_object_compile_under_forbid_unsafe() {
            fn assert_host<T: HostValue + Copy + Clone>() {}
            assert_host::<DerivedGenericProps<i32>>();
            assert_host::<DynamicExtProps>();
            assert_host::<DefaultedProps>();
            assert_host::<DefaultedProps<JsString>>();

            assert_eq!(
                DerivedGenericProps::<i32>::__MIRES_TS_TYPE,
                "{ readonly value: T }"
            );
            assert_eq!(
                DynamicExtProps::__MIRES_TS_TYPE,
                "Record<string, unknown> & { readonly tag: string }"
            );
            assert_eq!(
                DefaultedProps::<JsValue>::__MIRES_TS_TYPE,
                "{ readonly item?: T }"
            );

            let raw = JsValue::from_raw(19);
            let dyn_props = DynamicExtProps::from_value_unchecked(raw);
            assert_eq!(JsObject::from(dyn_props).as_value().raw(), 19);
            let def_props: DefaultedProps = DefaultedProps::from_value_unchecked(raw);
            assert_eq!(def_props.as_value().raw(), 19);
            let drv = DerivedGenericProps::<i32>::from_value_unchecked(raw);
            assert_eq!(drv.as_value().raw(), 19);

            fn check_edge_surfaces(
                drv: DerivedGenericProps<i32>,
                dyn_props: DynamicExtProps,
                def_props: DefaultedProps,
            ) {
                let _v: i32 = drv.value();
                let _t: JsString = dyn_props.tag();
                let _i: Option<JsValue> = def_props.item();
                let _ = DefaultedProps::<JsValue>::builder().item(None).build();
            }
            let _keep = check_edge_surfaces;
        }
    }
}
