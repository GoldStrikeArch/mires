//! The harness names the dependency `compiler_builtins` and imports it as
//! `sysroot_named`. Its name must not exempt a user crate from unwind checks.

#![no_std]
#![no_main]

struct Guard(f64);

impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { sysroot_named::host_note(self.0) };
    }
}

/// The diagnostic must use the dependency name visible at this call site.
#[unsafe(no_mangle)]
pub fn guarded_import(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    unsafe { sysroot_named::host_note(if throwing { -1.0 } else { 2.0 }) };
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
