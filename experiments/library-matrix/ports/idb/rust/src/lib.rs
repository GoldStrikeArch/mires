//! idb 8.0.4 in Rust: `idb` is the library (openDB, deleteDB, wrap, unwrap, transactions with
//! `done`, promisified store, index and cursor methods, the database shortcuts and `iterate`);
//! `session` plays a corpus script through it, as `libraries/idb/reference.mjs` drives npm idb.

#![deny(unsafe_code)]

extern crate alloc;

mod host;
mod idb;
mod script;
mod session;

use mires::{future_to_promise, js_export, JsValue};

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    future_to_promise(session::run(input))
}
