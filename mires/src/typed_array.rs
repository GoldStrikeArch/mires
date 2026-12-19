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

    /// Returns the underlying `ArrayBuffer`.
    #[must_use]
    pub fn buffer(&self) -> JsArrayBuffer {
        typed_array_buffer(self.as_value())
    }

    /// Returns the byte offset of this view within its underlying `ArrayBuffer`.
    #[must_use]
    pub fn byte_offset(&self) -> usize {
        typed_array_byte_offset(self.as_value())
    }

    /// Returns the byte length of this view.
    #[must_use]
    pub fn byte_length(&self) -> usize {
        self.len()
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

/// Checks whether `value` is a non-detached typed array with the given constructor and
/// `Symbol.toStringTag` name.
fn is_typed_array_instance(value: JsValue, ctor: JsValue, tag_name: &str) -> bool {
    if !array_buffer_is_view(value) || !value_constructor(value).strictly_equals(ctor) {
        return false;
    }
    let prototype = prototype_of(constructor_prototype(ctor));
    let descriptor = own_property_descriptor(prototype, to_string_tag(symbol_constructor()));
    let tag = call_getter(descriptor_getter(descriptor), value);
    if !tag.strictly_equals(JsValue::erase(tag_name)) {
        return false;
    }
    uint8_array_index_of(value, 0, f64::INFINITY).is_ok()
}

/// A native JavaScript `ArrayBuffer`.
#[crate::js_opaque(ts = "ArrayBuffer", crate = crate)]
#[derive(Clone, Copy)]
pub struct JsArrayBuffer(HostHandle);

impl JsArrayBuffer {
    /// Allocates a zero-filled `ArrayBuffer` of `byte_length` bytes.
    #[must_use]
    pub fn new(byte_length: usize) -> Self {
        array_buffer_new(byte_length)
    }

    /// Copies a Rust byte slice into a fresh `ArrayBuffer`.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        JsUint8Array::from_slice(bytes).buffer()
    }

    /// Copies every byte of this buffer into a fresh `Vec<u8>`.
    #[must_use]
    pub fn to_vec(&self) -> Vec<u8> {
        self.to_uint8_array().to_vec()
    }

    /// Returns the length of this buffer in bytes.
    #[must_use]
    pub fn byte_length(&self) -> usize {
        array_buffer_byte_length(*self)
    }

    /// Alias for [`byte_length`](Self::byte_length).
    #[must_use]
    pub fn len(&self) -> usize {
        self.byte_length()
    }

    /// Whether this buffer contains zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.byte_length() == 0
    }

    /// Returns a new `ArrayBuffer` containing a copy of bytes in `[begin, end)`.
    #[must_use]
    pub fn slice(&self, begin: usize, end: usize) -> Self {
        array_buffer_slice(*self, begin, end)
    }

    /// Wraps this buffer in a `Uint8Array` view covering all of its bytes.
    #[must_use]
    pub fn to_uint8_array(&self) -> JsUint8Array {
        uint8_array_from_buffer(*self)
    }
}

impl From<&[u8]> for JsArrayBuffer {
    fn from(bytes: &[u8]) -> Self {
        Self::from_slice(bytes)
    }
}

impl From<JsArrayBuffer> for Vec<u8> {
    fn from(value: JsArrayBuffer) -> Self {
        value.to_vec()
    }
}

impl TryFrom<JsValue> for JsArrayBuffer {
    type Error = JsValue;

    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        if value.is_object()
            && value_constructor(value).strictly_equals(array_buffer_constructor())
            && object_to_string(value).strictly_equals(JsValue::erase("[object ArrayBuffer]"))
        {
            Ok(Self::from_value_unchecked(value))
        } else {
            Err(value)
        }
    }
}

/// A native JavaScript `DataView` over an [`JsArrayBuffer`].
#[crate::js_opaque(ts = "DataView", crate = crate)]
#[derive(Clone, Copy)]
pub struct JsDataView(HostHandle);

impl JsDataView {
    /// Creates a `DataView` spanning all of `buffer`.
    #[must_use]
    pub fn new(buffer: JsArrayBuffer) -> Self {
        data_view_new(buffer)
    }

    /// Creates a `DataView` over `[byte_offset, byte_offset + byte_length)` in `buffer`.
    ///
    /// # Errors
    ///
    /// Returns the host `RangeError` if the requested slice exceeds `buffer.byteLength`.
    pub fn with_range(
        buffer: JsArrayBuffer,
        byte_offset: usize,
        byte_length: usize,
    ) -> Result<Self, JsValue> {
        data_view_new_range(buffer, byte_offset, byte_length)
    }

    /// Copies a Rust byte slice into a fresh `ArrayBuffer` and wraps it in a `DataView`.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Self {
        Self::new(JsArrayBuffer::from_slice(bytes))
    }

    /// Copies this view's bytes into a fresh `Vec<u8>`.
    #[must_use]
    pub fn to_vec(&self) -> Vec<u8> {
        uint8_array_from_buffer_range(self.buffer(), self.byte_offset(), self.byte_length())
            .to_vec()
    }

    /// Returns the underlying `ArrayBuffer`.
    #[must_use]
    pub fn buffer(&self) -> JsArrayBuffer {
        typed_array_buffer(self.as_value())
    }

    /// Returns the byte offset of this view within its underlying `ArrayBuffer`.
    #[must_use]
    pub fn byte_offset(&self) -> usize {
        typed_array_byte_offset(self.as_value())
    }

    /// Returns the byte length of this view.
    #[must_use]
    pub fn byte_length(&self) -> usize {
        data_view_byte_length(*self)
    }

    /// Alias for [`byte_length`](Self::byte_length).
    #[must_use]
    pub fn len(&self) -> usize {
        self.byte_length()
    }

    /// Whether this view contains zero bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.byte_length() == 0
    }

    /// Reads an unsigned 8-bit integer at `byte_offset`.
    #[must_use]
    pub fn get_u8(&self, byte_offset: usize) -> u8 {
        dv_get_u8(*self, byte_offset)
    }

    /// Reads a signed 8-bit integer at `byte_offset`.
    #[must_use]
    pub fn get_i8(&self, byte_offset: usize) -> i8 {
        dv_get_i8(*self, byte_offset)
    }

    /// Reads an unsigned 16-bit integer at `byte_offset`.
    #[must_use]
    pub fn get_u16(&self, byte_offset: usize, little_endian: bool) -> u16 {
        dv_get_u16(*self, byte_offset, little_endian)
    }

    /// Reads a signed 16-bit integer at `byte_offset`.
    #[must_use]
    pub fn get_i16(&self, byte_offset: usize, little_endian: bool) -> i16 {
        dv_get_i16(*self, byte_offset, little_endian)
    }

    /// Reads an unsigned 32-bit integer at `byte_offset`.
    #[must_use]
    pub fn get_u32(&self, byte_offset: usize, little_endian: bool) -> u32 {
        dv_get_u32(*self, byte_offset, little_endian)
    }

    /// Reads a signed 32-bit integer at `byte_offset`.
    #[must_use]
    pub fn get_i32(&self, byte_offset: usize, little_endian: bool) -> i32 {
        dv_get_i32(*self, byte_offset, little_endian)
    }

    /// Reads a 32-bit IEEE 754 float at `byte_offset`.
    #[must_use]
    pub fn get_f32(&self, byte_offset: usize, little_endian: bool) -> f32 {
        dv_get_f32(*self, byte_offset, little_endian)
    }

    /// Reads a 64-bit IEEE 754 float at `byte_offset`.
    #[must_use]
    pub fn get_f64(&self, byte_offset: usize, little_endian: bool) -> f64 {
        dv_get_f64(*self, byte_offset, little_endian)
    }

    /// Writes an unsigned 8-bit integer at `byte_offset`.
    pub fn set_u8(&mut self, byte_offset: usize, value: u8) {
        dv_set_u8(*self, byte_offset, value);
    }

    /// Writes a signed 8-bit integer at `byte_offset`.
    pub fn set_i8(&mut self, byte_offset: usize, value: i8) {
        dv_set_i8(*self, byte_offset, value);
    }

    /// Writes an unsigned 16-bit integer at `byte_offset`.
    pub fn set_u16(&mut self, byte_offset: usize, value: u16, little_endian: bool) {
        dv_set_u16(*self, byte_offset, value, little_endian);
    }

    /// Writes a signed 16-bit integer at `byte_offset`.
    pub fn set_i16(&mut self, byte_offset: usize, value: i16, little_endian: bool) {
        dv_set_i16(*self, byte_offset, value, little_endian);
    }

    /// Writes an unsigned 32-bit integer at `byte_offset`.
    pub fn set_u32(&mut self, byte_offset: usize, value: u32, little_endian: bool) {
        dv_set_u32(*self, byte_offset, value, little_endian);
    }

    /// Writes a signed 32-bit integer at `byte_offset`.
    pub fn set_i32(&mut self, byte_offset: usize, value: i32, little_endian: bool) {
        dv_set_i32(*self, byte_offset, value, little_endian);
    }

    /// Writes a 32-bit IEEE 754 float at `byte_offset`.
    pub fn set_f32(&mut self, byte_offset: usize, value: f32, little_endian: bool) {
        dv_set_f32(*self, byte_offset, value, little_endian);
    }

    /// Writes a 64-bit IEEE 754 float at `byte_offset`.
    pub fn set_f64(&mut self, byte_offset: usize, value: f64, little_endian: bool) {
        dv_set_f64(*self, byte_offset, value, little_endian);
    }
}

impl TryFrom<JsValue> for JsDataView {
    type Error = JsValue;

    fn try_from(value: JsValue) -> Result<Self, Self::Error> {
        if array_buffer_is_view(value)
            && value_constructor(value).strictly_equals(data_view_constructor())
            && object_to_string(value).strictly_equals(JsValue::erase("[object DataView]"))
        {
            Ok(Self::from_value_unchecked(value))
        } else {
            Err(value)
        }
    }
}

macro_rules! define_typed_array {
    (
        $(#[$meta:meta])*
        pub struct $name:ident($elem:ty, ts = $ts:literal, ctor_fn = $ctor_fn:ident, new_fn = $new_fn:ident, get_fn = $get_fn:ident, set_fn = $set_fn:ident, sub_fn = $sub_fn:ident, copy_fn = $copy_fn:ident);
    ) => {
        $(#[$meta])*
        #[crate::js_opaque(ts = $ts, crate = crate)]
        #[derive(Clone, Copy)]
        pub struct $name(HostHandle);

        impl $name {
            /// Allocates a zero-filled typed array of `length` elements.
            #[must_use]
            pub fn new(length: usize) -> Self {
                $new_fn(length)
            }

            /// Copies a Rust slice into a fresh host typed array of identical length.
            #[must_use]
            pub fn from_slice(values: &[$elem]) -> Self {
                let mut arr = Self::new(values.len());
                for (index, &value) in values.iter().enumerate() {
                    arr.set(index, value);
                }
                arr
            }

            /// Copies every element of this typed array into `destination`.
            ///
            /// # Panics
            ///
            /// Panics when `destination.len() != self.len()`.
            pub fn copy_to_slice(&self, destination: &mut [$elem]) {
                let len = self.len();
                assert!(
                    len == destination.len(),
                    concat!(stringify!($name), "::copy_to_slice: destination length differs from the view's")
                );
                for (index, slot) in destination.iter_mut().enumerate() {
                    *slot = $get_fn(*self, index);
                }
            }

            /// Copies this typed array's elements into a new `Vec`.
            #[must_use]
            pub fn to_vec(&self) -> Vec<$elem> {
                let len = self.len();
                let mut out = Vec::with_capacity(len);
                for index in 0..len {
                    out.push($get_fn(*self, index));
                }
                out
            }

            /// Returns the number of elements in this typed array.
            #[must_use]
            pub fn len(&self) -> usize {
                typed_array_length(self.as_value())
            }

            /// Whether this typed array contains zero elements.
            #[must_use]
            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }

            /// Returns the underlying `ArrayBuffer`.
            #[must_use]
            pub fn buffer(&self) -> JsArrayBuffer {
                typed_array_buffer(self.as_value())
            }

            /// Returns the byte offset of this view within its underlying `ArrayBuffer`.
            #[must_use]
            pub fn byte_offset(&self) -> usize {
                typed_array_byte_offset(self.as_value())
            }

            /// Returns the byte length of this view.
            #[must_use]
            pub fn byte_length(&self) -> usize {
                typed_array_byte_length(self.as_value())
            }

            /// Reads one element, or returns `None` when `index >= self.len()`.
            #[must_use]
            pub fn get(&self, index: usize) -> Option<$elem> {
                (index < self.len()).then(|| $get_fn(*self, index))
            }

            /// Writes one element. An out-of-bounds JavaScript typed-array write has no effect.
            pub fn set(&mut self, index: usize, value: $elem) {
                $set_fn(*self, index, value);
            }

            /// Returns a view over the checked half-open element range `[start, end)`.
            #[must_use]
            pub fn subarray(&self, start: usize, end: usize) -> Option<Self> {
                (start <= end && end <= self.len()).then(|| $sub_fn(*self, start, end))
            }

            /// Copies all of `source` at `offset` through native `TypedArray.prototype.set`.
            ///
            /// # Errors
            ///
            /// Returns the host exception if `offset + source.len() > self.len()` or a buffer is detached.
            pub fn copy_from(&mut self, source: Self, offset: usize) -> Result<(), JsValue> {
                $copy_fn(*self, source, offset)
            }
        }

        impl From<&[$elem]> for $name {
            fn from(values: &[$elem]) -> Self {
                Self::from_slice(values)
            }
        }

        impl From<$name> for Vec<$elem> {
            fn from(value: $name) -> Self {
                value.to_vec()
            }
        }

        impl TryFrom<JsValue> for $name {
            type Error = JsValue;

            fn try_from(value: JsValue) -> Result<Self, Self::Error> {
                if is_typed_array_instance(value, $ctor_fn(), $ts) {
                    Ok(Self::from_value_unchecked(value))
                } else {
                    Err(value)
                }
            }
        }

        js_bindings! {
            #[js(global, get = $ts)]
            fn $ctor_fn() -> JsValue;

            #[js(new = $ts)]
            fn $new_fn(length: usize) -> $name;

            #[js(index)]
            fn $get_fn(value: $name, index: usize) -> $elem;

            #[js(index_set)]
            fn $set_fn(value: $name, index: usize, item: $elem);

            #[js(method = "subarray")]
            fn $sub_fn(value: $name, start: usize, end: usize) -> $name;

            #[js(method = "set", fallible)]
            fn $copy_fn(value: $name, source: $name, offset: usize) -> Result<(), JsValue>;
        }
    };
}

define_typed_array! {
    /// A native JavaScript `Uint8ClampedArray` (for example, `ImageData.data`).
    pub struct JsUint8ClampedArray(
        u8,
        ts = "Uint8ClampedArray",
        ctor_fn = u8_clamped_ctor,
        new_fn = u8_clamped_new,
        get_fn = u8_clamped_get,
        set_fn = u8_clamped_set_idx,
        sub_fn = u8_clamped_subarray,
        copy_fn = u8_clamped_copy
    );
}

define_typed_array! {
    /// A native JavaScript `Float32Array`.
    pub struct JsFloat32Array(
        f32,
        ts = "Float32Array",
        ctor_fn = f32_array_ctor,
        new_fn = f32_array_new,
        get_fn = f32_array_get,
        set_fn = f32_array_set_idx,
        sub_fn = f32_array_subarray,
        copy_fn = f32_array_copy
    );
}

define_typed_array! {
    /// A native JavaScript `Float64Array`.
    pub struct JsFloat64Array(
        f64,
        ts = "Float64Array",
        ctor_fn = f64_array_ctor,
        new_fn = f64_array_new,
        get_fn = f64_array_get,
        set_fn = f64_array_set_idx,
        sub_fn = f64_array_subarray,
        copy_fn = f64_array_copy
    );
}

define_typed_array! {
    /// A native JavaScript `Int32Array`.
    pub struct JsInt32Array(
        i32,
        ts = "Int32Array",
        ctor_fn = i32_array_ctor,
        new_fn = i32_array_new,
        get_fn = i32_array_get,
        set_fn = i32_array_set_idx,
        sub_fn = i32_array_subarray,
        copy_fn = i32_array_copy
    );
}

define_typed_array! {
    /// A native JavaScript `Uint32Array`.
    pub struct JsUint32Array(
        u32,
        ts = "Uint32Array",
        ctor_fn = u32_array_ctor,
        new_fn = u32_array_new,
        get_fn = u32_array_get,
        set_fn = u32_array_set_idx,
        sub_fn = u32_array_subarray,
        copy_fn = u32_array_copy
    );
}

define_typed_array! {
    /// A native JavaScript `Uint16Array`.
    pub struct JsUint16Array(
        u16,
        ts = "Uint16Array",
        ctor_fn = u16_array_ctor,
        new_fn = u16_array_new,
        get_fn = u16_array_get,
        set_fn = u16_array_set_idx,
        sub_fn = u16_array_subarray,
        copy_fn = u16_array_copy
    );
}

js_bindings! {
    #[js(new = "Uint8Array")]
    fn uint8_array_new(length: usize) -> JsUint8Array;

    #[js(new = "Uint8Array")]
    fn uint8_array_from_buffer(buffer: JsArrayBuffer) -> JsUint8Array;

    #[js(new = "Uint8Array")]
    fn uint8_array_from_buffer_range(
        buffer: JsArrayBuffer,
        byte_offset: usize,
        byte_length: usize,
    ) -> JsUint8Array;

    #[js(call = "ArrayBuffer.isView")]
    fn array_buffer_is_view(value: JsValue) -> bool;

    #[js(global, get = "Uint8Array")]
    fn uint8_array_constructor() -> JsValue;

    #[js(global, get = "ArrayBuffer")]
    fn array_buffer_constructor() -> JsValue;

    #[js(global, get = "DataView")]
    fn data_view_constructor() -> JsValue;

    #[js(new = "ArrayBuffer")]
    fn array_buffer_new(byte_length: usize) -> JsArrayBuffer;

    #[js(get = "byteLength")]
    fn array_buffer_byte_length(buffer: JsArrayBuffer) -> usize;

    #[js(method = "slice")]
    fn array_buffer_slice(buffer: JsArrayBuffer, begin: usize, end: usize) -> JsArrayBuffer;

    #[js(new = "DataView")]
    fn data_view_new(buffer: JsArrayBuffer) -> JsDataView;

    #[js(new = "DataView", fallible)]
    fn data_view_new_range(
        buffer: JsArrayBuffer,
        byte_offset: usize,
        byte_length: usize,
    ) -> Result<JsDataView, JsValue>;

    #[js(get = "byteLength")]
    fn data_view_byte_length(view: JsDataView) -> usize;

    #[js(get = "length")]
    fn typed_array_length(value: JsValue) -> usize;

    #[js(get = "buffer")]
    fn typed_array_buffer(value: JsValue) -> JsArrayBuffer;

    #[js(get = "byteOffset")]
    fn typed_array_byte_offset(value: JsValue) -> usize;

    #[js(get = "byteLength")]
    fn typed_array_byte_length(value: JsValue) -> usize;

    #[js(call = "Object.prototype.toString.call")]
    fn object_to_string(value: JsValue) -> JsValue;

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

    #[js(method = "getUint8")]
    fn dv_get_u8(view: JsDataView, byte_offset: usize) -> u8;
    #[js(method = "getInt8")]
    fn dv_get_i8(view: JsDataView, byte_offset: usize) -> i8;
    #[js(method = "getUint16")]
    fn dv_get_u16(view: JsDataView, byte_offset: usize, little_endian: bool) -> u16;
    #[js(method = "getInt16")]
    fn dv_get_i16(view: JsDataView, byte_offset: usize, little_endian: bool) -> i16;
    #[js(method = "getUint32")]
    fn dv_get_u32(view: JsDataView, byte_offset: usize, little_endian: bool) -> u32;
    #[js(method = "getInt32")]
    fn dv_get_i32(view: JsDataView, byte_offset: usize, little_endian: bool) -> i32;
    #[js(method = "getFloat32")]
    fn dv_get_f32(view: JsDataView, byte_offset: usize, little_endian: bool) -> f32;
    #[js(method = "getFloat64")]
    fn dv_get_f64(view: JsDataView, byte_offset: usize, little_endian: bool) -> f64;
    #[js(method = "setUint8")]
    fn dv_set_u8(view: JsDataView, byte_offset: usize, value: u8);
    #[js(method = "setInt8")]
    fn dv_set_i8(view: JsDataView, byte_offset: usize, value: i8);
    #[js(method = "setUint16")]
    fn dv_set_u16(view: JsDataView, byte_offset: usize, value: u16, little_endian: bool);
    #[js(method = "setInt16")]
    fn dv_set_i16(view: JsDataView, byte_offset: usize, value: i16, little_endian: bool);
    #[js(method = "setUint32")]
    fn dv_set_u32(view: JsDataView, byte_offset: usize, value: u32, little_endian: bool);
    #[js(method = "setInt32")]
    fn dv_set_i32(view: JsDataView, byte_offset: usize, value: i32, little_endian: bool);
    #[js(method = "setFloat32")]
    fn dv_set_f32(view: JsDataView, byte_offset: usize, value: f32, little_endian: bool);
    #[js(method = "setFloat64")]
    fn dv_set_f64(view: JsDataView, byte_offset: usize, value: f64, little_endian: bool);
}

#[cfg(test)]
mod tests {
    use core::mem::size_of;

    use super::*;

    #[test]
    fn typed_array_and_binary_wrappers_are_transparent_and_carry_ts_types() {
        assert_eq!(JsUint8ClampedArray::__MIRES_TS_TYPE, "Uint8ClampedArray");
        assert_eq!(JsFloat32Array::__MIRES_TS_TYPE, "Float32Array");
        assert_eq!(JsFloat64Array::__MIRES_TS_TYPE, "Float64Array");
        assert_eq!(JsInt32Array::__MIRES_TS_TYPE, "Int32Array");
        assert_eq!(JsUint32Array::__MIRES_TS_TYPE, "Uint32Array");
        assert_eq!(JsUint16Array::__MIRES_TS_TYPE, "Uint16Array");
        assert_eq!(JsArrayBuffer::__MIRES_TS_TYPE, "ArrayBuffer");
        assert_eq!(JsDataView::__MIRES_TS_TYPE, "DataView");

        assert_eq!(size_of::<JsUint8ClampedArray>(), size_of::<HostHandle>());
        assert_eq!(size_of::<JsFloat32Array>(), size_of::<HostHandle>());
        assert_eq!(size_of::<JsFloat64Array>(), size_of::<HostHandle>());
        assert_eq!(size_of::<JsInt32Array>(), size_of::<HostHandle>());
        assert_eq!(size_of::<JsUint32Array>(), size_of::<HostHandle>());
        assert_eq!(size_of::<JsUint16Array>(), size_of::<HostHandle>());
        assert_eq!(size_of::<JsArrayBuffer>(), size_of::<HostHandle>());
        assert_eq!(size_of::<JsDataView>(), size_of::<HostHandle>());

        let raw = JsValue::from_raw(77);
        assert_eq!(
            JsFloat32Array::from_value_unchecked(raw).as_value().raw(),
            77
        );
        assert_eq!(
            JsArrayBuffer::from_value_unchecked(raw).as_value().raw(),
            77
        );
        assert_eq!(JsDataView::from_value_unchecked(raw).as_value().raw(), 77);
    }
}
