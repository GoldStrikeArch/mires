//! After MIR inlining, `middle` can leave its `UnwindTerminate(Abi)` edge in
//! the caller, whose cleanup was already removed. The unwind diagnostic must
//! still identify `middle` as the non-unwinding boundary.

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

#[inline(always)]
extern "C" fn middle(throwing: bool) {
    unsafe { host_note(if throwing { -1.0 } else { 2.0 }) };
}

/// Inlining must preserve the origin of the non-unwinding call for diagnostics.
#[unsafe(no_mangle)]
pub fn guarded_inlined(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    middle(throwing);
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
