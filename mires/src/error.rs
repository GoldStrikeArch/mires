//! Ergonomic error type for `mires` Rust-to-JavaScript functions and [`FromJs`](crate::FromJs) decoding.

use alloc::string::{String, ToString};
use core::fmt;

use crate::codec::{js_exception_message, push_usize_decimal};
use crate::JsValue;

/// A lightweight JavaScript-facing error carrying a UTF-8 message and, on `cfg(mires)`, an
/// optional retained host JavaScript exception value.
///
/// Works identically in `#![no_std]` + `alloc` crates, `mires-std` crates, and native host
/// `cargo test` runs. Field and index path prefixes are assembled without `core::fmt`, keeping
/// browser bundles free of Rust formatting machinery unless the caller formats the error
/// explicitly.
#[derive(Clone)]
pub struct JsError {
    message: String,
    #[cfg(mires)]
    raw: Option<JsValue>,
}

impl fmt::Debug for JsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsError")
            .field("message", &self.message)
            .finish()
    }
}

impl PartialEq for JsError {
    fn eq(&self, other: &Self) -> bool {
        self.message == other.message
    }
}

impl Eq for JsError {}

/// Alias for [`JsError`], used by [`FromJs`](crate::FromJs) and JSON codec APIs.
pub type JsDecodeError = JsError;

impl JsError {
    /// Creates a new `JsError` from any string-like message.
    #[must_use]
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            #[cfg(mires)]
            raw: None,
        }
    }

    /// Returns the error message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Returns the underlying host JavaScript exception value if this error originated from a
    /// caught JS exception on the `mires` JS target.
    #[must_use]
    pub fn raw(&self) -> Option<JsValue> {
        #[cfg(mires)]
        {
            self.raw
        }
        #[cfg(not(mires))]
        {
            None
        }
    }

    /// Alias for [`raw`](Self::raw), returning the retained host JS exception cause if present.
    #[must_use]
    pub fn cause(&self) -> Option<JsValue> {
        self.raw()
    }

    /// Prefixes this error with a struct field or variant name (`"<field>: <msg>"`) without
    /// pulling `core::fmt`.
    #[must_use]
    pub fn with_field(field: &str, err: Self) -> Self {
        let mut out = String::with_capacity(field.len() + 2 + err.message.len());
        out.push_str(field);
        out.push_str(": ");
        out.push_str(&err.message);
        Self {
            message: out,
            #[cfg(mires)]
            raw: err.raw,
        }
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
        Self {
            message: out,
            #[cfg(mires)]
            raw: err.raw,
        }
    }

    /// Wraps an opaque JavaScript exception value (`Error`, string, or arbitrary thrown value),
    /// retaining the original value for [`raw`](Self::raw) / [`cause`](Self::cause) on `cfg(mires)`.
    #[must_use]
    pub fn from_js_value(value: JsValue) -> Self {
        let detail = js_exception_message(value);
        let message = if detail.is_empty() {
            String::from("JavaScript error")
        } else {
            detail
        };
        Self {
            message,
            #[cfg(mires)]
            raw: Some(value),
        }
    }

    /// Builds an error from an opaque JavaScript exception value (`Error` or string), prefixing
    /// `fallback_prefix` and retaining `err` for [`raw`](Self::raw) / [`cause`](Self::cause) on
    /// `cfg(mires)`.
    #[must_use]
    pub fn from_js_exception(fallback_prefix: &str, err: JsValue) -> Self {
        let detail = js_exception_message(err);
        let message = if detail.is_empty() {
            String::from(fallback_prefix)
        } else {
            let mut out = String::with_capacity(fallback_prefix.len() + 2 + detail.len());
            out.push_str(fallback_prefix);
            out.push_str(": ");
            out.push_str(&detail);
            out
        };
        Self {
            message,
            #[cfg(mires)]
            raw: Some(err),
        }
    }

    /// Converts this error into a JavaScript `Error` value on the `mires` JS target (attaching
    /// any retained host exception as `.cause`).
    ///
    /// # Panics
    ///
    /// Panics when called on a non-`mires` native host target.
    #[must_use]
    pub fn to_js_value(&self) -> JsValue {
        #[cfg(mires)]
        {
            crate::js_bindings! {
                crate = crate;
                #[js(global, new = "Error")]
                fn js_new_error(msg: &str) -> JsValue;
            }
            let err = js_new_error(self.message.as_str());
            if let Some(cause) = self.raw {
                crate::js_prop_set(err, "cause", cause);
            }
            err
        }
        #[cfg(not(mires))]
        {
            panic!("mires::JsError::to_js_value is only available on the mires JS target")
        }
    }

    /// Throws this error as a synchronous JavaScript `Error` on the `mires` JS target (attaching
    /// any retained host exception as `.cause`).
    ///
    /// On native host targets (such as `cargo test`), panics with the error message.
    pub fn throw(self) -> ! {
        #[cfg(mires)]
        {
            crate::throw_value(self.to_js_value())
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
        Self::new(message)
    }
}

impl From<&str> for JsError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

impl From<JsValue> for JsError {
    fn from(value: JsValue) -> Self {
        Self::from_js_value(value)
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

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests {
    use super::*;

    #[test]
    fn js_error_from_js_value_conversion_typechecks() {
        fn convert(val: JsValue) -> JsError {
            val.into()
        }
        let _keep: fn(JsValue) -> JsError = convert;
    }

    #[test]
    #[should_panic(
        expected = "mires::JsError::to_js_value is only available on the mires JS target"
    )]
    fn js_error_to_js_value_panics_cleanly_on_host() {
        let _ = JsError::new("boom").to_js_value();
    }
}
