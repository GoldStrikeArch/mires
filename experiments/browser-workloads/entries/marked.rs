#![deny(unsafe_code)]

extern crate browser_workloads;

use mires::{js_export, JsValue};

#[js_export]
pub fn workload_run(options: JsValue) -> JsValue {
    let markdown = browser_workloads::host::get(options, "markdown");
    let result = browser_workloads::marked::render(markdown.read());
    JsValue::erase(result.as_str())
}
