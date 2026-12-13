//! Ergonomic error type for `mires` Rust-to-JavaScript functions and [`FromJs`](crate::FromJs) decoding.

use alloc::string::{String, ToString};
use core::fmt;

use crate::codec::{js_exception_message, push_usize_decimal};
use crate::JsValue;

/// A lightweight JavaScript-facing error carrying a UTF-8 message.
///
/// Works identically in `#![no_std]` + `alloc` crates, `mires-std` crates, and native host
/// `cargo test` runs. Field and index path prefixes are assembled without `core::fmt`, keeping
/// browser bundles free of Rust formatting machinery unless the caller formats the error
/// explicitly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsError {
    message: String,
}

/// Alias for [`JsError`], used by [`FromJs`](crate::FromJs) and JSON codec APIs.
pub type JsDecodeError = JsError;

impl JsError {
    /// Creates a new `JsError` from any string-like message.
    #[must_use]
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }

    /// Returns the error message.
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

    /// Builds an error from an opaque JavaScript exception value (`Error` or string).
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

    /// Throws this error as a synchronous JavaScript `Error` on the `mires` JS target.
    ///
    /// On native host targets (such as `cargo test`), panics with the error message.
    pub fn throw(self) -> ! {
        #[cfg(mires)]
        {
            crate::js_bindings! {
                crate = crate;
                #[js(global, new = "Error")]
                fn js_new_error(msg: &str) -> JsValue;
            }
            crate::throw_value(js_new_error(self.message.as_str()))
        }
        #[cfg(not(mires))]
        {
            panic!("{}", self.message)
        }
    }
}

impl fmt::Display for JsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl core::error::Error for JsError {}

impl From<String> for JsError {
    fn from(message: String) -> Self {
        Self { message }
    }
}

impl From<&str> for JsError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<fmt::Error> for JsError {
    fn from(error: fmt::Error) -> Self {
        Self::new(error.to_string())
    }
}

impl From<JsError> for String {
    fn from(error: JsError) -> Self {
        error.message
    }
}
