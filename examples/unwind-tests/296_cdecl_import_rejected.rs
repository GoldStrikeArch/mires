//! The `cdecl` ABI also prevents unwinding. The diagnostic must identify the
//! actual ABI and suggest `extern "C-unwind"`.

#![no_std]
#![no_main]
#![allow(unsupported_calling_conventions)]

unsafe extern "cdecl" {
    fn host_note(value: f64);
}

struct Guard(f64);

impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { host_note(self.0) };
    }
}

/// The harness can detect a dropped guard separately from a successful host call.
#[unsafe(no_mangle)]
pub fn guarded_import(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    unsafe { host_note(if throwing { -1.0 } else { 2.0 }) };
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
