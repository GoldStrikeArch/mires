#![no_std]
#![no_main]
#![deny(unsafe_code)]
use mires::{js_export, JsValue};
#[js_export]
pub fn start(case: u32, token: JsValue) -> JsValue {
    let future = cleanup_provider::work(case, token);
    mires::future_to_promise(future)
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
