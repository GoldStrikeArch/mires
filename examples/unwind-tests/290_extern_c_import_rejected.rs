//! Rustc omits the cleanup edge for an `extern "C"` import. In unwind mode,
//! accepting this call would leak the guard on a host throw. Fixture 291 uses
//! the unwind-capable ABI. In abort mode the throw bypasses cleanup.

#![no_std]
#![no_main]

unsafe extern "C" {
    fn host_note(value: f64);
}

struct Guard(f64);

impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { host_note(self.0) };
    }
}

/// The harness throws on `-1` and records `1` when the guard drops.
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
