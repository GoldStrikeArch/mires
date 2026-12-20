//! The guard is local but the C ABI function is in a dependency. Without its
//! body the caller cannot rule out an escaping host exception.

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

/// The guard lives in this crate while the host call lives in the dependency.
#[unsafe(no_mangle)]
pub fn guarded_dependency(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    unwind_dep::middle(throwing);
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
