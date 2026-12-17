#![deny(unsafe_code)]

extern crate browser_workloads;

use mires::{JsValue, js_export};

#[js_export]
pub fn workload_run(options: JsValue) -> JsValue {
    browser_workloads::idb_lines::roundtrip(options)
}
