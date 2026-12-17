#![deny(unsafe_code)]

extern crate browser_workloads;

use mires::{js_export, JsUint8Array, JsValue};

#[js_export]
pub fn workload_run(options: JsValue) -> JsValue {
    let text = browser_workloads::host::get(options, "text");
    let compressed = browser_workloads::fflate::gzip_store(text.read::<&str>().as_bytes());
    JsUint8Array::from_slice(&compressed).as_value()
}
