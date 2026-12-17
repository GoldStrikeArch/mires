#![deny(unsafe_code)]

extern crate browser_workloads;

use mires::js_export;

#[js_export]
pub fn workload_register() {
    browser_workloads::workbox_direct::register();
}
