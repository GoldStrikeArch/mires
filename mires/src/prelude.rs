//! Common imports for `mires` Rust-to-JavaScript modules.
//!
//! ```
//! use mires::prelude::*;
//! ```

pub use crate::{
    callback, from_json_str, js, js_bindings, js_export, js_extern, js_opaque, spawn_local,
    spawn_local_catch, to_json_string, FromJs, JsArray, JsDecodeError, JsError, JsFn, JsObject,
    JsString, JsValue, Promise, ToJs, TypedPromise,
};
