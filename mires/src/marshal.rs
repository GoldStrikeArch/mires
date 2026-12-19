//! Compiler-driven JS↔Rust boundary marshaling intrinsics powered by `mires-link`'s `MarshalPool`.
//!
//! Unlike [`crate::ToJs`] / [`crate::FromJs`], these intrinsics require **zero** `#[derive(...)]`
//! attributes or trait implementations on `T`: the compiler inspects the monomorphized type
//! descriptor directly and synthesizes deduplicated `$m_in_N` / `$m_out_N` marshalers for any
//! Rust type — including foreign `crates.io` structs, `Vec`, `String`, `Option`, `Result`, `Box`,
//! cyclic ADTs, tuples, fixed arrays, slices, and host-backed `HashMap` / `HashSet`.

use alloc::string::String;
#[cfg(mires)]
use core::cell::Cell;

use crate::{JsDecodeError, JsString, JsValue};

/// Converts any Rust value `&T` directly into a native JavaScript [`JsValue`] via compiler-driven
/// `MarshalPool` lowering, without requiring any trait bounds or `#[derive(...)]` on `T`.
///
/// Borrowing `&T` preserves Rust ownership and `Drop` semantics in the caller. Unlike
/// `#[js_export]` return values, top-level `Result<T, E>` is marshaled as a tagged object
/// (`{ TAG: "Ok", _0: ... } | { TAG: "Err", _0: ... }`) rather than throwing on `Err`.
///
/// # Panics
///
/// Panics when called on a non-`mires` native host target.
#[must_use]
pub fn marshal_to_js<T: ?Sized>(value: &T) -> JsValue {
    #[cfg(mires)]
    {
        __mires_marshal_to_js(value)
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        panic!("mires::marshal_to_js is only available on the mires JS target")
    }
}

/// Converts a native JavaScript [`JsValue`] into any Rust type `T` via compiler-driven
/// `MarshalPool` lowering, catching any synchronous JavaScript exception as [`JsDecodeError`].
///
/// # Errors
///
/// Returns [`JsDecodeError`] if JavaScript throws during marshaling (for example a `TypeError`
/// when reading an unexpected host shape).
///
/// # Panics
///
/// Panics when called on a non-`mires` native host target.
pub fn marshal_from_js<T>(value: JsValue) -> Result<T, JsDecodeError> {
    #[cfg(mires)]
    {
        let out: Cell<Option<T>> = Cell::new(None);
        crate::try_host(|| {
            out.set(Some(__mires_marshal_from_js::<T>(value)));
            JsValue::undefined()
        })
        .map_err(|err| JsDecodeError::from_js_exception("marshal_from_js failed", err))?;
        out.into_inner()
            .ok_or_else(|| JsDecodeError::new("marshal_from_js produced no value"))
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        panic!("mires::marshal_from_js is only available on the mires JS target")
    }
}

/// Converts a native JavaScript [`JsValue`] directly into any Rust type `T` via compiler-driven
/// `MarshalPool` lowering without a `try`/`catch` boundary.
///
/// Prefer [`marshal_from_js`] for untrusted JavaScript inputs; use this variant when the input
/// shape is already trusted and zero exception-wrapper overhead is desired.
///
/// # Panics
///
/// Panics when called on a non-`mires` native host target.
#[must_use]
pub fn marshal_from_js_unchecked<T>(value: JsValue) -> T {
    #[cfg(mires)]
    {
        __mires_marshal_from_js(value)
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        panic!("mires::marshal_from_js_unchecked is only available on the mires JS target")
    }
}

/// Converts `&T` via JSON-safe `MarshalPool` lowering and serializes it into a native
/// [`JsString`] using `JSON.stringify`, without requiring any trait bounds or `#[derive(...)]`
/// on `T`.
///
/// In JSON mode: `Vec<u8>` emits a plain JSON array `[1, 2]`, `Option::None` emits `null`,
/// `i64`/`u64` converts to a finite JS number, `char` emits a 1-character string, and tuple
/// structs emit JSON arrays.
///
/// # Errors
///
/// Returns [`JsDecodeError`] if `JSON.stringify` throws or produces `undefined`.
///
/// # Panics
///
/// Panics when called on a non-`mires` native host target.
pub fn marshal_to_json_js<T: ?Sized>(value: &T) -> Result<JsString, JsDecodeError> {
    #[cfg(mires)]
    {
        let wrapped = __MiresJsonRef(value);
        crate::json_stringify(__mires_marshal_to_js(&wrapped))
            .map_err(|err| JsDecodeError::from_js_exception("JSON.stringify failed", err))
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        panic!("mires::marshal_to_json_js is only available on the mires JS target")
    }
}

/// Converts `&T` via [`marshal_to_js`] and serializes it into an owned Rust [`String`] using
/// `JSON.stringify`, without requiring any trait bounds or `#[derive(...)]` on `T`.
///
/// # Errors
///
/// Returns [`JsDecodeError`] if `JSON.stringify` throws or produces `undefined`.
///
/// # Panics
///
/// Panics when called on a non-`mires` native host target.
pub fn marshal_to_json<T: ?Sized>(value: &T) -> Result<String, JsDecodeError> {
    #[cfg(mires)]
    {
        marshal_to_json_js(value).map(JsString::to_rust_string)
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        panic!("mires::marshal_to_json is only available on the mires JS target")
    }
}

/// Parses a native [`JsString`] via `JSON.parse` and unmarshals the result into `T` via
/// [`marshal_from_js_json`], without requiring any trait bounds or `#[derive(...)]` on `T`.
///
/// # Errors
///
/// Returns [`JsDecodeError`] if `json` is invalid JSON or unmarshaling into `T` throws.
///
/// # Panics
///
/// Panics when called on a non-`mires` native host target.
pub fn marshal_from_json_js<T>(json: JsString) -> Result<T, JsDecodeError> {
    #[cfg(mires)]
    {
        let parsed = crate::json_parse_js(json)
            .map_err(|err| JsDecodeError::from_js_exception("JSON.parse failed", err))?;
        marshal_from_js_json(parsed)
    }
    #[cfg(not(mires))]
    {
        let _ = json;
        panic!("mires::marshal_from_json_js is only available on the mires JS target")
    }
}

/// Parses a JSON `&str` via `JSON.parse` and unmarshals the result into `T` via JSON-safe
/// `MarshalPool` lowering, without requiring any trait bounds or `#[derive(...)]` on `T`.
///
/// # Errors
///
/// Returns [`JsDecodeError`] if `json` is invalid JSON or unmarshaling into `T` throws.
///
/// # Panics
///
/// Panics when called on a non-`mires` native host target.
pub fn marshal_from_json<T>(json: &str) -> Result<T, JsDecodeError> {
    #[cfg(mires)]
    {
        let parsed = crate::json_parse(json)
            .map_err(|err| JsDecodeError::from_js_exception("JSON.parse failed", err))?;
        marshal_from_js_json(parsed)
    }
    #[cfg(not(mires))]
    {
        let _ = json;
        panic!("mires::marshal_from_json is only available on the mires JS target")
    }
}

/// Converts a JSON-parsed JavaScript [`JsValue`] (for example from `JSON.parse` or Fetch
/// `response.json()`) into any Rust type `T` via JSON-safe `MarshalPool` lowering, without
/// requiring any trait bounds or `#[derive(...)]` on `T`.
///
/// Unlike [`marshal_from_js`], this matches the JSON wire format produced by
/// [`marshal_to_json_js`] / [`marshal_to_json`] (`i64`/`u64` from finite JS numbers, `Vec<u8>`
/// from plain JSON arrays, `Option::None` from `null`, `char` from 1-character strings, and
/// serde-JSON-compatible enum/tuple shapes).
///
/// # Errors
///
/// Returns [`JsDecodeError`] if JavaScript throws during unmarshaling (for example a `TypeError`
/// when reading an unexpected JSON shape).
///
/// # Panics
///
/// Panics when called on a non-`mires` native host target.
pub fn marshal_from_js_json<T>(value: JsValue) -> Result<T, JsDecodeError> {
    #[cfg(mires)]
    {
        let out: Cell<Option<T>> = Cell::new(None);
        crate::try_host(|| {
            let wrapped: __MiresJsonOwned<T> = __mires_marshal_from_js(value);
            out.set(Some(wrapped.0));
            JsValue::undefined()
        })
        .map_err(|err| JsDecodeError::from_js_exception("marshal_from_json failed", err))?;
        out.into_inner()
            .ok_or_else(|| JsDecodeError::new("marshal_from_json produced no value"))
    }
    #[cfg(not(mires))]
    {
        let _ = value;
        panic!("mires::marshal_from_js_json is only available on the mires JS target")
    }
}

#[cfg(mires)]
struct __MiresJsonRef<'a, T: ?Sized>(&'a T);

#[cfg(mires)]
struct __MiresJsonOwned<T>(T);

#[cfg(mires)]
#[allow(
    unsafe_code,
    reason = "marshal marker link_section lowered by mires-link"
)]
#[unsafe(link_section = "mires.export.tojs.v1")]
#[inline(never)]
fn __mires_marshal_to_js<T: ?Sized>(value: &T) -> JsValue {
    let _ = value;
    JsValue::undefined()
}

#[cfg(mires)]
#[allow(
    unsafe_code,
    reason = "marshal marker link_section lowered by mires-link"
)]
#[unsafe(link_section = "mires.export.fromjs.v1")]
#[inline(never)]
fn __mires_marshal_from_js<T>(value: JsValue) -> T {
    let _ = value;
    crate::abort("mires::marshal_from_js marker is lowered by mires-link")
}

#[cfg(all(not(mires), test))]
#[forbid(unsafe_code)]
mod tests {
    use alloc::boxed::Box;
    use alloc::string::String;
    use alloc::vec::Vec;

    use super::*;

    #[expect(
        dead_code,
        reason = "compile-time type-check fixture for zero-derive marshal APIs"
    )]
    struct ForeignNoDerives {
        name: String,
        items: Vec<i32>,
        next: Option<Box<ForeignNoDerives>>,
        outcome: Result<String, i32>,
    }

    #[test]
    fn marshal_apis_type_check_for_zero_derive_and_unsized_types() {
        fn check_types(val: &ForeignNoDerives, raw: JsValue, js_str: JsString) {
            let _ = marshal_to_js(val);
            let _ = marshal_to_js(&42_i32);
            let _ = marshal_to_js(&());
            let _ = marshal_to_js("hello");
            let _ = marshal_to_js(&[1_i32, 2, 3][..]);
            let _ = marshal_to_json(val);
            let _ = marshal_to_json("hello");
            let _ = marshal_to_json_js(val);
            let _: Result<ForeignNoDerives, JsDecodeError> = marshal_from_js(raw);
            let _: Result<ForeignNoDerives, JsDecodeError> = marshal_from_js_json(raw);
            let _: ForeignNoDerives = marshal_from_js_unchecked(raw);
            let _: Result<ForeignNoDerives, JsDecodeError> = marshal_from_json("{}");
            let _: Result<ForeignNoDerives, JsDecodeError> = marshal_from_json_js(js_str);
        }
        let _keep: fn(&ForeignNoDerives, JsValue, JsString) = check_types;
    }

    #[test]
    #[should_panic(expected = "mires::marshal_to_js is only available on the mires JS target")]
    fn marshal_to_js_panics_cleanly_on_host() {
        let _ = marshal_to_js(&42_i32);
    }

    #[test]
    #[should_panic(expected = "mires::marshal_from_js is only available on the mires JS target")]
    fn marshal_from_js_panics_cleanly_on_host() {
        let _ = marshal_from_js::<i32>(JsValue::from_raw(0));
    }

    #[test]
    #[should_panic(
        expected = "mires::marshal_from_js_unchecked is only available on the mires JS target"
    )]
    fn marshal_from_js_unchecked_panics_cleanly_on_host() {
        let _ = marshal_from_js_unchecked::<i32>(JsValue::from_raw(0));
    }

    #[test]
    #[should_panic(expected = "mires::marshal_to_json is only available on the mires JS target")]
    fn marshal_to_json_panics_cleanly_on_host() {
        let _ = marshal_to_json(&42_i32);
    }

    #[test]
    #[should_panic(expected = "mires::marshal_from_json is only available on the mires JS target")]
    fn marshal_from_json_panics_cleanly_on_host() {
        let _ = marshal_from_json::<i32>("42");
    }

    #[test]
    #[should_panic(
        expected = "mires::marshal_from_js_json is only available on the mires JS target"
    )]
    fn marshal_from_js_json_panics_cleanly_on_host() {
        let _ = marshal_from_js_json::<i32>(JsValue::from_raw(0));
    }
}
