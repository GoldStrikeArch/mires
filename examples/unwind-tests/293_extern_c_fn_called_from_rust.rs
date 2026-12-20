//! The caller of `middle` holds a guard. Rustc omits the cleanup edge because
//! `middle` uses the C ABI, yet a host exception can escape from it. In unwind
//! mode the diagnostic must identify that boundary.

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

#[inline(never)]
extern "C" fn middle(throwing: bool) {
    unsafe { host_note(if throwing { -1.0 } else { 2.0 }) };
}

/// The live guard belongs to the caller of `middle`, so its cleanup edge matters.
#[unsafe(no_mangle)]
pub fn guarded_middle(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    middle(throwing);
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
