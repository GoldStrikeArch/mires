//! Common imports for `mires` Rust-to-JavaScript modules.
//!
//! ```
//! use mires::prelude::*;
//! ```

pub use crate::{
    callback, callback_mut, callback_once, from_json_str, import_chunk, import_chunk_typed, js,
    js_bindings, js_export, js_extern, js_init, js_interface, js_once, js_opaque, marshal_from_js,
    marshal_from_json, marshal_to_js, marshal_to_json, spawn_local, spawn_local_catch,
    spawn_local_scoped, spawn_local_scoped_catch, to_json_string, with_scoped_fn,
    with_scoped_fn_mut, with_scoped_fn_once, DisposableCallback, FromJs, HostBox, JsArray,
    JsDecodeError, JsError, JsFn, JsObject, JsString, JsValue, Promise, SpawnScope, ToJs,
    TypedPromise,
};
