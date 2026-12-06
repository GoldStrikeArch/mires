//! Native JavaScript strings and arrays at a typed host boundary.

use core::marker::PhantomData;

use crate::{js_bindings, HostHandle, HostValue, JsValue};

/// A JavaScript string.
///
/// This is not a Rust [`str`] or [`alloc::string::String`]. Its indices and length are UTF-16
/// code units, matching JavaScript's native string operations.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct JsString {
    #[allow(dead_code, reason = "opaque host handle lowered by backend")]
    handle: HostHandle,
}

impl crate::host::sealed::Sealed for JsString {}
impl HostValue for JsString {
    fn accepts(value: JsValue) -> bool {
        value.is_string()
    }
}

impl JsString {
    /// Copies a Rust string into a native JavaScript string.
    #[must_use]
    pub fn new(value: &str) -> Self {
        JsValue::erase(value).read()
    }

    /// Converts any JavaScript host value into a native JavaScript string via `String(value)`
    /// without pulling Rust's `core::fmt` formatting machinery into the compiled bundle.
    #[must_use]
    pub fn from_js_value(value: JsValue) -> Self {
        js_string_from_value(value)
    }

    /// Converts a Rust [`HostValue`] (such as `i32`, `u32`, `u64`, `usize`, `f64`, `bool`, or
    /// `&str`) directly into a native JavaScript string via `String(value)` with zero `core::fmt`
    /// overhead.
    #[must_use]
    pub fn from_host<T: HostValue>(value: T) -> Self {
        js_string_from_value(JsValue::erase(value))
    }

    /// Converts a Rust Unicode scalar value (`char`) into a native JavaScript string via
    /// `String.fromCodePoint(codePoint)` with zero `core::fmt` overhead.
    #[must_use]
    pub fn from_char(value: char) -> Self {
        string_from_code_point(value as u32)
    }

    /// Returns the number of UTF-16 code units.
    #[must_use]
    pub fn len(&self) -> usize {
        string_len(*self)
    }

    /// Whether the string has no UTF-16 code units.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns one UTF-16 code unit, or `None` when `index` is out of bounds.
    #[must_use]
    pub fn code_unit_at(&self, index: usize) -> Option<u16> {
        (index < self.len()).then(|| string_char_code_at(*self, index))
    }

    /// Returns the native substring between two UTF-16 indices.
    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> Self {
        string_slice(*self, start, end)
    }

    /// Returns the concatenation of two native strings.
    #[must_use]
    pub fn concat(&self, other: Self) -> Self {
        string_concat(*self, other)
    }

    /// Returns the concatenation of this native string and a Rust `&str`.
    #[must_use]
    pub fn concat_str(&self, other: &str) -> Self {
        self.concat(Self::new(other))
    }

    /// Copies this native JavaScript string into an owned Rust [`alloc::string::String`].
    #[must_use]
    pub fn to_rust_string(self) -> alloc::string::String {
        alloc::string::String::from(self.as_value().read::<&str>())
    }

    /// Erases the string to an opaque host value.
    #[must_use]
    pub fn as_value(self) -> JsValue {
        JsValue::erase(self)
    }
}

impl From<JsString> for alloc::string::String {
    fn from(value: JsString) -> Self {
        value.to_rust_string()
    }
}

impl From<&str> for JsString {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<&alloc::string::String> for JsString {
    fn from(value: &alloc::string::String) -> Self {
        Self::new(value.as_str())
    }
}

impl From<alloc::string::String> for JsString {
    fn from(value: alloc::string::String) -> Self {
        Self::new(value.as_str())
    }
}

impl From<char> for JsString {
    fn from(value: char) -> Self {
        Self::from_char(value)
    }
}

macro_rules! impl_js_string_from_host {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for JsString {
                fn from(value: $ty) -> Self {
                    Self::from_host(value)
                }
            }
        )*
    };
}

impl_js_string_from_host!(
    bool, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);

impl From<JsString> for JsValue {
    fn from(value: JsString) -> Self {
        value.as_value()
    }
}

impl TryFrom<JsValue> for JsString {
    type Error = JsValue;

    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        value.try_read()
    }
}

/// A JavaScript array whose elements have the host representation of `T`.
///
/// Length, construction, and erasure methods work for any `T`. Typed element access (`get`,
/// `get_checked`, `set`, `push`, `pop_checked`) is available for any `T: HostValue` (validating
/// element types through [`JsValue::read`] / [`JsValue::try_read`]). `HostValue` / `TryFrom<JsValue>`
/// remain restricted to `JsArray<JsValue>` because `Array.isArray` checks the outer array without
/// scanning every element.
#[repr(transparent)]
pub struct JsArray<T> {
    #[allow(dead_code, reason = "opaque host handle lowered by backend")]
    handle: HostHandle,
    marker: PhantomData<fn(T) -> T>,
}

impl<T> Clone for JsArray<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for JsArray<T> {}

impl crate::host::sealed::Sealed for JsArray<JsValue> {}
impl HostValue for JsArray<JsValue> {
    fn accepts(value: JsValue) -> bool {
        array_is_array(value)
    }
}

impl<T> JsArray<T> {
    /// Creates an empty native array.
    #[must_use]
    pub fn new() -> Self {
        Self::from_value_unchecked(array_new().as_value())
    }

    /// Returns the array length.
    #[must_use]
    pub fn len(&self) -> usize {
        array_len(self.as_untyped())
    }

    /// Whether the array has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Erases the element type marker, viewing this array as `JsArray<JsValue>`.
    #[must_use]
    pub fn as_untyped(self) -> JsArray<JsValue> {
        JsArray {
            handle: self.handle,
            marker: PhantomData,
        }
    }

    /// Erases the array to an opaque host value.
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.handle.as_value()
    }

    /// Wraps an opaque [`JsValue`] as a typed `JsArray<T>` without runtime element checks.
    #[must_use]
    pub fn from_value_unchecked(value: JsValue) -> Self {
        Self {
            handle: HostHandle::from_value(value),
            marker: PhantomData,
        }
    }
}

/// Error returned by [`JsArray::try_get_checked`] when an element cannot be read as `T`.
#[derive(Clone, Copy)]
pub enum JsArrayGetError {
    /// The requested index is greater than or equal to the array's length.
    OutOfBounds,
    /// An element exists at `index`, but its runtime JavaScript value failed [`HostValue`]
    /// validation for `T`.
    TypeMismatch(JsValue),
}

impl core::fmt::Debug for JsArrayGetError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutOfBounds => f.write_str("JsArrayGetError::OutOfBounds"),
            Self::TypeMismatch(_) => f.write_str("JsArrayGetError::TypeMismatch(..)"),
        }
    }
}

impl core::fmt::Display for JsArrayGetError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutOfBounds => f.write_str("JavaScript array index out of bounds"),
            Self::TypeMismatch(_) => f.write_str("JavaScript array element has unexpected type"),
        }
    }
}

impl core::error::Error for JsArrayGetError {}

impl<T: HostValue> JsArray<T> {
    /// Reads an index as `T`.
    ///
    /// For `JsArray<JsValue>`, a missing index returns JavaScript `undefined`. For typed
    /// elements (`JsString`, `i32`, etc.), validates the element type via [`JsValue::read`].
    #[must_use]
    pub fn get(&self, index: usize) -> T {
        array_get(self.as_untyped(), index).read()
    }

    /// Reads an index as `Option<T>`, returning `None` when out of bounds, `undefined`, or of an
    /// unexpected runtime type.
    #[must_use]
    pub fn get_checked(&self, index: usize) -> Option<T> {
        let raw = array_get(self.as_untyped(), index);
        if raw.is_undefined() {
            None
        } else {
            raw.try_read().ok()
        }
    }

    /// Reads an index as `T`, distinguishing out-of-bounds indices ([`JsArrayGetError::OutOfBounds`])
    /// from elements whose runtime JavaScript value does not match `T`
    /// ([`JsArrayGetError::TypeMismatch`]).
    pub fn try_get_checked(&self, index: usize) -> Result<T, JsArrayGetError> {
        if index >= self.len() {
            return Err(JsArrayGetError::OutOfBounds);
        }
        let raw = array_get(self.as_untyped(), index);
        raw.try_read().map_err(JsArrayGetError::TypeMismatch)
    }

    /// Writes an index using JavaScript array semantics.
    pub fn set(&mut self, index: usize, value: T) {
        array_set(self.as_untyped(), index, JsValue::erase(value));
    }

    /// Appends one value and returns the new length.
    pub fn push(&mut self, value: T) -> usize {
        array_push(self.as_untyped(), JsValue::erase(value))
    }

    /// Removes and returns the final element, or `None` if empty / `undefined` / mismatched type.
    #[must_use]
    pub fn pop_checked(&mut self) -> Option<T> {
        let raw = array_pop(self.as_untyped());
        if raw.is_undefined() {
            None
        } else {
            raw.try_read().ok()
        }
    }
}

impl JsArray<JsValue> {
    /// Removes and returns the final value. An empty array returns JavaScript `undefined`.
    pub fn pop(&mut self) -> JsValue {
        array_pop(*self)
    }
}

impl<T> Default for JsArray<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> From<JsArray<T>> for JsValue {
    fn from(value: JsArray<T>) -> Self {
        value.as_value()
    }
}

impl TryFrom<JsValue> for JsArray<JsValue> {
    type Error = JsValue;

    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        value.try_read()
    }
}

js_bindings! {
    #[js(call = "String")]
    fn js_string_from_value(value: JsValue) -> JsString;

    #[js(call = "String.fromCodePoint")]
    fn string_from_code_point(code_point: u32) -> JsString;

    #[js(get = "length")]
    fn string_len(value: JsString) -> usize;

    #[js(method = "charCodeAt")]
    fn string_char_code_at(value: JsString, index: usize) -> u16;

    #[js(method = "slice")]
    fn string_slice(value: JsString, start: usize, end: usize) -> JsString;

    #[js(method = "concat")]
    fn string_concat(value: JsString, other: JsString) -> JsString;

    #[js(new = "Array")]
    fn array_new() -> JsArray<JsValue>;

    #[js(call = "Array.isArray")]
    fn array_is_array(value: JsValue) -> bool;

    #[js(get = "length")]
    fn array_len(value: JsArray<JsValue>) -> usize;

    #[js(index)]
    fn array_get(value: JsArray<JsValue>, index: usize) -> JsValue;

    #[js(index_set)]
    fn array_set(value: JsArray<JsValue>, index: usize, item: JsValue);

    #[js(method = "push")]
    fn array_push(value: JsArray<JsValue>, item: JsValue) -> usize;

    #[js(method = "pop")]
    fn array_pop(value: JsArray<JsValue>) -> JsValue;
}
