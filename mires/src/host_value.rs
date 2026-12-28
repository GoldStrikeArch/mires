//! Native JavaScript strings and arrays at a typed host boundary.

use core::marker::PhantomData;

use crate::{js_bindings, HostHandle, HostValue, JsValue};

/// A JavaScript string.
///
/// This is not a Rust [`str`] or [`alloc::string::String`]. Its indices and length are UTF-16
/// code units, matching JavaScript's native string operations.
///
/// Implements [`core::fmt::Display`], [`core::fmt::Debug`], [`Default`], [`PartialEq`], [`Eq`],
/// and direct equality comparisons against `str`, `&str`, and [`alloc::string::String`].
///
/// ```no_run
/// use mires::prelude::*;
///
/// let title = JsString::new("mires");
/// assert_eq!(title, "mires");
/// assert_eq!(format!("hello, {title}!"), "hello, mires!");
/// assert_eq!(JsString::default(), "");
/// ```
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct JsString {
    handle: HostHandle,
}

impl crate::host::sealed::Sealed for JsString {}
impl HostValue for JsString {
    #[inline(always)]
    fn accepts(value: JsValue) -> bool {
        value.is_string()
    }
}

impl JsString {
    /// Copies a Rust string into a native JavaScript string.
    #[inline(always)]
    #[must_use]
    pub fn new(value: &str) -> Self {
        JsValue::erase(value).read()
    }

    /// Converts any JavaScript host value into a native JavaScript string via `String(value)`
    /// without pulling Rust's `core::fmt` formatting machinery into the compiled bundle.
    #[inline(always)]
    #[must_use]
    pub fn from_js_value(value: JsValue) -> Self {
        js_string_from_value(value)
    }

    /// Converts a Rust [`HostValue`] (such as `i32`, `u32`, `u64`, `usize`, `f64`, `bool`, or
    /// `&str`) directly into a native JavaScript string via `String(value)` with zero `core::fmt`
    /// overhead.
    #[inline(always)]
    #[must_use]
    pub fn from_host<T: HostValue>(value: T) -> Self {
        js_string_from_value(JsValue::erase(value))
    }

    /// Converts a Rust Unicode scalar value (`char`) into a native JavaScript string via
    /// `String.fromCodePoint(codePoint)` with zero `core::fmt` overhead.
    #[inline(always)]
    #[must_use]
    pub fn from_char(value: char) -> Self {
        string_from_code_point(value as u32)
    }

    /// Returns the number of UTF-16 code units.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        string_len(*self)
    }

    /// Whether the string has no UTF-16 code units.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns one UTF-16 code unit, or `None` when `index` is out of bounds.
    #[inline(always)]
    #[must_use]
    pub fn code_unit_at(&self, index: usize) -> Option<u16> {
        if index < self.len() {
            Some(string_char_code_at(*self, index))
        } else {
            None
        }
    }

    /// Returns the native substring between two UTF-16 indices.
    #[inline(always)]
    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> Self {
        string_slice(*self, start, end)
    }

    /// Returns the concatenation of two native strings.
    #[inline(always)]
    #[must_use]
    pub fn concat(&self, other: Self) -> Self {
        string_concat(*self, other)
    }

    /// Returns the concatenation of this native string and a Rust `&str`.
    #[inline(always)]
    #[must_use]
    pub fn concat_str(&self, other: &str) -> Self {
        self.concat(Self::new(other))
    }

    /// Copies this native JavaScript string into an owned Rust [`alloc::string::String`].
    #[inline(always)]
    #[must_use]
    pub fn to_rust_string(self) -> alloc::string::String {
        alloc::string::String::from(self.as_value().read::<&str>())
    }

    /// Erases the string to an opaque host value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(self) -> JsValue {
        JsValue::erase(self)
    }
}

impl Default for JsString {
    #[inline(always)]
    fn default() -> Self {
        Self::new("")
    }
}

impl PartialEq for JsString {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        #[cfg(mires)]
        {
            self.as_value().strictly_equals(other.as_value())
        }
        #[cfg(not(mires))]
        {
            self.handle.0 == other.handle.0
        }
    }
}

impl Eq for JsString {}

impl core::hash::Hash for JsString {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        #[cfg(mires)]
        {
            let len = self.len();
            state.write_usize(len);
            let mut i = 0;
            while i < len {
                state.write_u16(string_char_code_at(*self, i));
                i += 1;
            }
        }
        #[cfg(not(mires))]
        {
            state.write_u32(self.handle.0);
        }
    }
}

impl core::fmt::Debug for JsString {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        #[cfg(mires)]
        {
            core::fmt::Debug::fmt(self.as_value().read::<&str>(), f)
        }
        #[cfg(not(mires))]
        {
            f.debug_tuple("JsString").field(&self.handle.0).finish()
        }
    }
}

impl core::fmt::Display for JsString {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        #[cfg(mires)]
        {
            // Sound: on `cfg(mires)`, `JsValue::read::<&str>()` encodes the JS UTF-16 string via
            // `__rt.bstr_in` (WHATWG `TextEncoder`), producing valid UTF-8 with zero intermediate
            // `String` allocation while preserving width, alignment, and precision flags in `f`.
            core::fmt::Display::fmt(self.as_value().read::<&str>(), f)
        }
        #[cfg(not(mires))]
        {
            write!(f, "JsString({})", self.handle.0)
        }
    }
}

impl PartialEq<str> for JsString {
    #[inline(always)]
    fn eq(&self, other: &str) -> bool {
        self.as_value().strictly_equals(JsValue::erase(other))
    }
}

impl PartialEq<&str> for JsString {
    #[inline(always)]
    fn eq(&self, other: &&str) -> bool {
        *self == **other
    }
}

impl PartialEq<alloc::string::String> for JsString {
    #[inline(always)]
    fn eq(&self, other: &alloc::string::String) -> bool {
        *self == *other.as_str()
    }
}

impl PartialEq<JsString> for str {
    #[inline(always)]
    fn eq(&self, other: &JsString) -> bool {
        *other == *self
    }
}

impl PartialEq<JsString> for &str {
    #[inline(always)]
    fn eq(&self, other: &JsString) -> bool {
        *other == **self
    }
}

impl PartialEq<JsString> for alloc::string::String {
    #[inline(always)]
    fn eq(&self, other: &JsString) -> bool {
        *other == *self.as_str()
    }
}

impl From<JsString> for alloc::string::String {
    #[inline(always)]
    fn from(value: JsString) -> Self {
        value.to_rust_string()
    }
}

impl From<&str> for JsString {
    #[inline(always)]
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<&alloc::string::String> for JsString {
    #[inline(always)]
    fn from(value: &alloc::string::String) -> Self {
        Self::new(value.as_str())
    }
}

impl From<alloc::string::String> for JsString {
    #[inline(always)]
    fn from(value: alloc::string::String) -> Self {
        Self::new(value.as_str())
    }
}

impl From<char> for JsString {
    #[inline(always)]
    fn from(value: char) -> Self {
        Self::from_char(value)
    }
}

macro_rules! impl_js_string_from_host {
    ($($ty:ty),* $(,)?) => {
        $(
            impl From<$ty> for JsString {
                #[inline(always)]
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
    #[inline(always)]
    fn from(value: JsString) -> Self {
        value.as_value()
    }
}

impl TryFrom<JsValue> for JsString {
    type Error = JsValue;

    #[inline(always)]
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
pub struct JsArray<T = JsValue> {
    handle: HostHandle,
    marker: PhantomData<fn(T) -> T>,
}

impl<T> Clone for JsArray<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for JsArray<T> {}

impl<T> crate::host::sealed::Sealed for JsArray<T> {}
impl HostValue for JsArray<JsValue> {
    #[inline(always)]
    fn accepts(value: JsValue) -> bool {
        array_is_array(value)
    }
}

impl<T> JsArray<T> {
    /// Creates an empty native array.
    #[inline(always)]
    #[must_use]
    pub fn new() -> Self {
        Self::from_value_unchecked(array_new().as_value())
    }

    /// Returns the array length.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        array_len(self.as_untyped())
    }

    /// Whether the array has no elements.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Erases the element type marker, viewing this array as `JsArray<JsValue>`.
    #[inline(always)]
    #[must_use]
    pub fn as_untyped(self) -> JsArray<JsValue> {
        JsArray {
            handle: self.handle,
            marker: PhantomData,
        }
    }

    /// Erases the array to an opaque host value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.handle.as_value()
    }

    /// Wraps an opaque [`JsValue`] as a typed `JsArray<T>` without runtime element checks.
    #[inline(always)]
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
    #[inline(always)]
    #[must_use]
    pub fn get(&self, index: usize) -> T {
        array_get(self.as_untyped(), index).read()
    }

    /// Reads an index as `Option<T>`, returning `None` when out of bounds, `undefined`, or of an
    /// unexpected runtime type.
    #[inline(always)]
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
    #[inline(always)]
    pub fn try_get_checked(&self, index: usize) -> Result<T, JsArrayGetError> {
        if index >= self.len() {
            return Err(JsArrayGetError::OutOfBounds);
        }
        let raw = array_get(self.as_untyped(), index);
        raw.try_read().map_err(JsArrayGetError::TypeMismatch)
    }

    /// Writes an index using JavaScript array semantics.
    #[inline(always)]
    pub fn set(&mut self, index: usize, value: T) {
        array_set(self.as_untyped(), index, JsValue::erase(value));
    }

    /// Appends one value and returns the new length.
    #[inline(always)]
    pub fn push(&mut self, value: T) -> usize {
        array_push(self.as_untyped(), JsValue::erase(value))
    }

    /// Removes and returns the final element, or `None` if empty / `undefined` / mismatched type.
    #[inline(always)]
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
    #[inline(always)]
    pub fn pop(&mut self) -> JsValue {
        array_pop(*self)
    }

    /// Collects any iterator of [`IntoJsArg`](crate::IntoJsArg) values (including `&str`,
    /// `String`, `&String`, numbers, booleans, and host handles) into a native `JsArray<JsValue>`.
    #[inline]
    #[must_use]
    pub fn from_args<M, A>(iter: impl IntoIterator<Item = A>) -> Self
    where
        A: crate::IntoJsArg<M>,
    {
        let mut arr = Self::new();
        for item in iter {
            arr.push(item.into_js_arg());
        }
        arr
    }
}

impl<T: HostValue, U: Into<T>> core::iter::FromIterator<U> for JsArray<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = U>>(iter: I) -> Self {
        let mut arr = Self::new();
        for item in iter {
            arr.push(item.into());
        }
        arr
    }
}

impl<T: HostValue, U: Into<T>> core::iter::Extend<U> for JsArray<T> {
    #[inline]
    fn extend<I: IntoIterator<Item = U>>(&mut self, iter: I) {
        for item in iter {
            self.push(item.into());
        }
    }
}

impl<T: HostValue, U: Into<T>, const N: usize> From<[U; N]> for JsArray<T> {
    #[inline]
    fn from(items: [U; N]) -> Self {
        items.into_iter().collect()
    }
}

impl<T: HostValue, U: Into<T>> From<alloc::vec::Vec<U>> for JsArray<T> {
    #[inline]
    fn from(items: alloc::vec::Vec<U>) -> Self {
        items.into_iter().collect()
    }
}

impl<T: HostValue, U: Clone + Into<T>> From<&[U]> for JsArray<T> {
    #[inline]
    fn from(items: &[U]) -> Self {
        items.iter().cloned().collect()
    }
}

impl<T> Default for JsArray<T> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl<T> From<JsArray<T>> for JsValue {
    #[inline(always)]
    fn from(value: JsArray<T>) -> Self {
        value.as_value()
    }
}

impl TryFrom<JsValue> for JsArray<JsValue> {
    type Error = JsValue;

    #[inline(always)]
    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        value.try_read()
    }
}

/// Extension methods for decoding JavaScript host handles (including `#[js_interface]` views,
/// `#[js_opaque]` handles, and built-in handle types such as [`JsValue`],
/// [`JsObject`](crate::JsObject), and [`JsString`]) into owned Rust types or encoding a Rust value
/// into a host handle.
///
/// Provided via a trait rather than inherent methods on `#[js_interface]` structs so user inherent
/// `impl` blocks and `js_bindings!` methods named `decode`, `decode_or_default`, or `from_rust`
/// take priority without `E0592` collisions. Implemented only for host-handle types (not Rust
/// primitives such as `u32`, `i32`, `f64`, `bool`, or `&str`) so user extension traits defining
/// `decode` on primitives never hit `E0034` ambiguity with `use mires::prelude::*`.
pub trait JsInterfaceExt: HostValue {
    /// Decodes this JavaScript host value into any Rust type via compiler-driven marshaling
    /// ([`JsValue::decode`]), without requiring `#[derive(FromJs)]` or `serde`.
    ///
    /// # Errors
    ///
    /// Returns [`JsDecodeError`](crate::JsDecodeError) if JavaScript throws while decoding `T`.
    ///
    /// # Panics
    ///
    /// Panics when called on a non-`mires` native host target.
    #[inline]
    fn decode<T>(&self) -> Result<T, crate::JsDecodeError> {
        JsValue::erase(*self).decode()
    }

    /// Decodes this JavaScript host value into `T`, returning `T::default()` if nullish or if
    /// decoding fails ([`JsValue::decode_or_default`]).
    ///
    /// # Panics
    ///
    /// Panics when called on a non-`mires` native host target.
    #[inline]
    #[must_use]
    fn decode_or_default<T: Default>(&self) -> T {
        JsValue::erase(*self).decode_or_default()
    }

    /// Encodes a Rust value into a JavaScript value ([`JsValue::encode`]) and validates/reads it
    /// as `Self`.
    ///
    /// # Panics
    ///
    /// Panics when called on a non-`mires` native host target, or throws a JavaScript `TypeError`
    /// if the encoded value does not satisfy `Self`'s [`HostValue`] contract.
    #[inline]
    #[must_use]
    fn from_rust<T: ?Sized>(value: &T) -> Self {
        JsValue::encode(value).read()
    }
}

impl JsInterfaceExt for HostHandle {}
impl JsInterfaceExt for JsValue {}
impl JsInterfaceExt for crate::JsObject {}
impl JsInterfaceExt for JsString {}
impl JsInterfaceExt for JsArray<JsValue> {}
impl JsInterfaceExt for crate::Promise {}
impl<T> JsInterfaceExt for crate::TypedPromise<T> {}
impl<Args, Ret> JsInterfaceExt for crate::JsFn<Args, Ret> {}
impl JsInterfaceExt for crate::JsUint8Array {}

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

#[cfg(all(test, not(mires)))]
#[forbid(unsafe_code)]
mod tests {
    use alloc::format;
    use alloc::string::String;
    use core::fmt::{Debug, Display};
    use core::hash::{Hash, Hasher};

    use super::*;

    #[derive(Debug, Default, PartialEq, Eq)]
    struct Labelled {
        title: JsString,
        tag: Option<JsString>,
    }

    struct Fnv1aHasher(u64);

    impl Fnv1aHasher {
        const fn new() -> Self {
            Self(0xcbf2_9ce4_8422_2325)
        }
    }

    impl Hasher for Fnv1aHasher {
        fn finish(&self) -> u64 {
            self.0
        }

        fn write(&mut self, bytes: &[u8]) {
            for &byte in bytes {
                self.0 ^= u64::from(byte);
                self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }

    fn hash_of<T: Hash>(value: &T) -> u64 {
        let mut h = Fnv1aHasher::new();
        value.hash(&mut h);
        h.finish()
    }

    fn assert_js_string_traits<T>()
    where
        T: Default
            + Clone
            + Copy
            + PartialEq
            + Eq
            + Hash
            + Debug
            + Display
            + PartialEq<str>
            + PartialEq<&'static str>
            + PartialEq<String>,
        str: PartialEq<T>,
        for<'a> &'a str: PartialEq<T>,
        String: PartialEq<T>,
    {
    }

    #[test]
    fn js_string_traits_compile_under_forbid_unsafe() {
        assert_js_string_traits::<JsString>();

        fn check_js_string_ergonomics(a: JsString, b: JsString, owned: String) {
            let _eq_self: bool = a == b;
            let _ne_self: bool = a != b;
            let _eq_str_ref: bool = a == "hello";
            let _eq_str_ref_sym: bool = "hello" == a;
            let _eq_str_slice: bool = <JsString as PartialEq<str>>::eq(&a, "hello");
            let _eq_str_slice_sym: bool = <str as PartialEq<JsString>>::eq("hello", &a);
            let _eq_string: bool = a == owned;
            let _eq_string_sym: bool = owned == a;
            let _empty: JsString = JsString::default();
            let _fmt_display: String = format!("{a:>8}");
            let _fmt_debug: String = format!("{a:?}");
            let _derived = Labelled::default();
            let _derived_eq: bool = _derived
                == Labelled {
                    title: a,
                    tag: Some(b),
                };
            let _derived_dbg: String = format!("{_derived:?}");
        }
        let _keep: fn(JsString, JsString, String) = check_js_string_ergonomics;
    }

    #[test]
    #[should_panic(expected = "mires host markers are only meaningful to mires")]
    fn js_string_default_panics_cleanly_on_host() {
        let _ = JsString::default();
    }

    #[test]
    fn js_string_implements_standard_traits() {
        assert_js_string_traits::<JsString>();

        let a = JsString {
            handle: HostHandle::from_raw(7),
        };
        let b = JsString {
            handle: HostHandle::from_raw(7),
        };
        let c = JsString {
            handle: HostHandle::from_raw(42),
        };

        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(hash_of(&a), hash_of(&b));
        assert_ne!(hash_of(&a), hash_of(&c));
        assert_eq!(format!("{a:?}"), "JsString(7)");
        assert_eq!(format!("{a}"), "JsString(7)");
    }
}
