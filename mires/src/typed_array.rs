//! Typed byte operations provided by the JavaScript host.

use alloc::vec::Vec;

use crate::{js_bindings, HostHandle, HostValue, JsValue};

/// A native JavaScript `Uint8Array`.
///
/// Conversion from an opaque value checks its public constructor against the current realm's
/// `Uint8Array`, verifies the intrinsic element kind, and rejects detached storage (returning
/// `Err` from [`JsValue::try_read`] / `TryFrom` or raising `TypeError` from [`JsValue::read`]).
/// These checks apply at conversion time; another alias can later detach the buffer.
/// Copies between two values use the host's overlap-safe `TypedArray.prototype.set` operation.
///
/// # Bulk byte crossings
///
/// Bytes cross between Rust and the host only by copy, in bulk whatever the length.
/// [`from_slice`](Self::from_slice) (also `From<&[u8]>`) is one host operation that hands the host a
/// fresh `Uint8Array`. [`to_vec`](Self::to_vec) (also `From<JsUint8Array> for Vec<u8>`) and
/// [`copy_to_slice`](Self::copy_to_slice) are two: the length read that sizes the destination, then
/// one copy. The two sides never share storage: a later write to the Rust buffer is not visible
/// through the `Uint8Array`, and a later write to the `Uint8Array` is not visible to Rust.
///
/// A length is read from the view's internal slots, never from its `length` property, so an own
/// `length` a host defines on the instance changes nothing here. A view whose buffer was detached
/// after the conversion has length zero: [`len`](Self::len) answers 0, `to_vec` returns an empty
/// `Vec`, and `copy_to_slice` panics unless its destination is empty.
///
/// The export raises nothing but a compiler abort: a value that is not a Rust byte slice and an
/// allocation the engine refuses both abort. The length read runs no host code, and refuses a
/// `JsUint8Array` that does not hold a `Uint8Array` with a `TypeError`, as a mismatched
/// [`JsValue::read`] does. The import's copy checks its source the same way and aborts before it
/// writes if the lengths disagree.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct JsUint8Array {
    handle: HostHandle,
}

impl crate::host::sealed::Sealed for JsUint8Array {}
impl HostValue for JsUint8Array {
    fn accepts(value: JsValue) -> bool {
        if !array_buffer_is_view(value)
            || !value_constructor(value).strictly_equals(uint8_array_constructor())
        {
            return false;
        }
        let prototype = prototype_of(constructor_prototype(uint8_array_constructor()));
        let descriptor = own_property_descriptor(prototype, to_string_tag(symbol_constructor()));
        let tag = call_getter(descriptor_getter(descriptor), value);
        if !tag.strictly_equals(JsValue::erase("Uint8Array")) {
            return false;
        }
        // indexOf validates attachment before its Infinity fast exit, without reading or
        // writing an element. Catching the host `TypeError` via `fallible` lets `accepts`
        // return `false` cleanly so `JsValue::try_read` never throws on detached buffers,
        // while `JsValue::read` still rejects them with `TypeError`.
        uint8_array_index_of(value, 0, f64::INFINITY).is_ok()
    }
}

impl JsUint8Array {
    /// Allocates zero-filled host byte storage of exactly `length` bytes.
    #[must_use]
    pub fn new(length: usize) -> Self {
        uint8_array_new(length)
    }

    /// Copies a Rust byte slice into a fresh `Uint8Array` of exactly `bytes.len()` bytes.
    ///
    /// The whole range is copied by one host operation, which raises nothing but a compiler abort.
    /// The result shares no storage with `bytes`.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        crate::host::host_u8array_from_bytes(bytes)
    }

    /// Copies every byte of this view into `destination`: a length read, then one copy.
    ///
    /// # Panics
    ///
    /// When `destination.len()` is not this view's [`len`](Self::len), as
    /// `<[u8]>::copy_from_slice` does, before anything is written. A detached view has length
    /// zero.
    pub fn copy_to_slice(&self, destination: &mut [u8]) {
        assert!(
            self.len() == destination.len(),
            "JsUint8Array::copy_to_slice: destination length differs from the view's"
        );
        crate::host::host_u8array_into_bytes(*self, destination);
    }

    /// Copies this view's bytes into a new `Vec<u8>` of exactly [`len`](Self::len) bytes: a length
    /// read, then one copy. A detached view gives an empty `Vec`.
    #[must_use]
    pub fn to_vec(&self) -> Vec<u8> {
        let mut bytes = alloc::vec![0; self.len()];
        crate::host::host_u8array_into_bytes(*self, &mut bytes);
        bytes
    }

    /// Returns the number of bytes in this view, from its internal slots: an own `length`
    /// property does not shadow it, and a detached view has length zero.
    #[must_use]
    pub fn len(&self) -> usize {
        crate::host::host_u8array_length(*self)
    }

    /// Whether this view contains no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads one byte, or returns `None` when `index` is out of bounds.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<u8> {
        (index < self.len()).then(|| uint8_array_get(*self, index))
    }

    /// Writes one byte. An out-of-bounds JavaScript typed-array write has no effect.
    pub fn set(&mut self, index: usize, value: u8) {
        uint8_array_set_index(*self, index, value);
    }

    /// Returns a view over the checked half-open byte range.
    #[must_use]
    pub fn subarray(&self, start: usize, end: usize) -> Option<Self> {
        (start <= end && end <= self.len()).then(|| uint8_array_subarray(*self, start, end))
    }

    /// Copies all of `source` at `offset` through native typed-array `.set()` semantics.
    ///
    /// The operation is valid for disjoint arrays and overlapping views of the same buffer. A
    /// detached buffer or insufficient destination range is returned as the original host error.
    pub fn copy_from(&mut self, source: Self, offset: usize) -> Result<(), JsValue> {
        uint8_array_set(*self, source, offset)
    }

    /// Erases the typed view to an opaque host value.
    #[must_use]
    pub fn as_value(self) -> JsValue {
        JsValue::erase(self)
    }
}

impl From<JsUint8Array> for JsValue {
    fn from(value: JsUint8Array) -> Self {
        value.as_value()
    }
}

/// [`JsUint8Array::from_slice`].
impl From<&[u8]> for JsUint8Array {
    fn from(bytes: &[u8]) -> Self {
        Self::from_slice(bytes)
    }
}

/// [`JsUint8Array::to_vec`].
impl From<JsUint8Array> for Vec<u8> {
    fn from(value: JsUint8Array) -> Self {
        value.to_vec()
    }
}

impl TryFrom<JsValue> for JsUint8Array {
    type Error = JsValue;

    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        value.try_read()
    }
}

js_bindings! {
    #[js(new = "Uint8Array")]
    fn uint8_array_new(length: usize) -> JsUint8Array;

    #[js(call = "ArrayBuffer.isView")]
    fn array_buffer_is_view(value: JsValue) -> bool;

    #[js(global, get = "Uint8Array")]
    fn uint8_array_constructor() -> JsValue;

    #[js(get = "constructor")]
    fn value_constructor(value: JsValue) -> JsValue;

    #[js(get = "prototype")]
    fn constructor_prototype(value: JsValue) -> JsValue;

    #[js(call = "Object.getPrototypeOf")]
    fn prototype_of(value: JsValue) -> JsValue;

    #[js(global, get = "Symbol")]
    fn symbol_constructor() -> JsValue;

    #[js(get = "toStringTag")]
    fn to_string_tag(value: JsValue) -> JsValue;

    #[js(call = "Object.getOwnPropertyDescriptor")]
    fn own_property_descriptor(value: JsValue, key: JsValue) -> JsValue;

    #[js(get = "get")]
    fn descriptor_getter(value: JsValue) -> JsValue;

    #[js(method = "call")]
    fn call_getter(getter: JsValue, value: JsValue) -> JsValue;

    #[js(call = "Uint8Array.prototype.indexOf.call", fallible)]
    fn uint8_array_index_of(value: JsValue, search: u8, start: f64) -> Result<isize, JsValue>;

    #[js(index)]
    fn uint8_array_get(value: JsUint8Array, index: usize) -> u8;

    #[js(index_set)]
    fn uint8_array_set_index(value: JsUint8Array, index: usize, item: u8);

    #[js(method = "subarray")]
    fn uint8_array_subarray(value: JsUint8Array, start: usize, end: usize) -> JsUint8Array;

    #[js(method = "set", fallible)]
    fn uint8_array_set(
        value: JsUint8Array,
        source: JsUint8Array,
        offset: usize,
    ) -> Result<(), JsValue>;
}
