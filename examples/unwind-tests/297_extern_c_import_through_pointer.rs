//! No direct call names the import. Its function pointer's ABI determines
//! whether rustc keeps a cleanup edge. The harness defines the global
//! `host_note` so the stored pointer resolves.

#![no_std]
#![no_main]

unsafe extern "C" {
    fn host_note(value: f64);
}

static NOTE: unsafe extern "C" fn(f64) = host_note;

struct Guard(f64);

impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { NOTE(self.0) };
    }
}

/// The import is reachable only through the stored pointer.
#[unsafe(no_mangle)]
pub fn guarded_pointer(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    unsafe { NOTE(if throwing { -1.0 } else { 2.0 }) };
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
