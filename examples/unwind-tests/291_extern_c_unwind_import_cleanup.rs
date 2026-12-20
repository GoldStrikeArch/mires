//! The `extern "C-unwind"` import keeps its cleanup edge in unwind mode.
//! The host must catch its original marker in both modes. Only unwind mode
//! drops the guard on the exceptional path.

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

/// The harness distinguishes a normal return (`2`), a throw (`-1`) and a drop (`1`).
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
