//! A host callback owns its capture environment and does not run captured Rust destructors.

#![no_std]
#![no_main]
#![deny(unsafe_code)]

use mires::{callback, invoke, js_bindings, js_export, JsValue};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

js_bindings! {
    #[js(call = "console.log")]
    fn log(label: &str, value: JsValue);
}

struct Capture;

impl Drop for Capture {
    fn drop(&mut self) {
        log("capture-drop", JsValue::erase(true));
    }
}

#[js_export(name = "rust_entry")]
pub fn rust_entry() {
    let capture = Capture;
    let cb = callback(move || {
        let _ = &capture;
        log("callback-run", JsValue::erase(true));
        JsValue::erase("done")
    });
    let result = invoke(cb, JsValue::undefined(), &[]);
    log(
        "callback-return",
        JsValue::erase(result.strictly_equals(JsValue::erase("done"))),
    );
}
