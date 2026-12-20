//! The host call can unwind, but the exported function uses the C ABI.
//! In unwind mode its cleanup ends at `UnwindTerminate(Abi)`. The guard must
//! drop and the host must receive the original exception. Abort mode skips
//! the guard only on the exceptional path.

#![no_std]
#![no_main]

unsafe extern "C-unwind" {
    fn host_note(value: f64);
}

struct Guard(f64);

impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { host_note(self.0) };
    }
}

/// The guard records `7` so the harness can distinguish cleanup from the host call.
#[unsafe(no_mangle)]
pub extern "C" fn exported_guard(throwing: bool) -> u32 {
    let _guard = Guard(7.0);
    unsafe { host_note(if throwing { -1.0 } else { 2.0 }) };
    5
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
