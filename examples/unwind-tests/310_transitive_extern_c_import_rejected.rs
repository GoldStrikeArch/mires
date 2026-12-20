//! The C bridge has no guard of its own. Only following its call to the
//! foreign import reveals the hazard to the guard held by its caller.

#![no_std]
#![no_main]

unsafe extern "C-unwind" {
    fn host_note(value: f64);
}

unsafe extern "C" {
    fn host_throw(throwing: bool);
}

struct Guard(f64);

impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { host_note(self.0) };
    }
}

#[inline(never)]
pub extern "C" fn bridge(throwing: bool) {
    unsafe { host_throw(throwing) };
}

/// Calls `bridge(throwing)` while holding `Guard(1.0)`.
#[unsafe(no_mangle)]
pub fn audit_entry(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    bridge(throwing);
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
