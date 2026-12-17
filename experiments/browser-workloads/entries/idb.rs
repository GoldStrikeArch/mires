#![deny(unsafe_code)]

extern crate browser_workloads;

use mires::{js_export, JsValue};

#[js_export]
pub fn workload_run(options: JsValue) -> JsValue {
    browser_workloads::idb::roundtrip(options)
}
