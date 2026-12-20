//! The mutually recursive C functions have no throwing path. The transitive
//! check must accept the cycle in both modes. The subsequent host call tests
//! that the guard still runs on a throw in unwind mode.

#![no_std]
#![no_main]

use core::hint::black_box;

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
pub extern "C" fn even(n: u32) -> bool {
    if n == 0 {
        true
    } else {
        odd(n - 1)
    }
}

#[inline(never)]
pub extern "C" fn odd(n: u32) -> bool {
    if n == 0 {
        false
    } else {
        even(n - 1)
    }
}

/// The host throws on `9` after the cycle returns. The guard records `1`, so a throw
/// produces `[9, 1]` in unwind mode and `[9]` in abort mode.
#[unsafe(no_mangle)]
pub fn guarded_pure_cycle(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    let ok = even(black_box(4));
    unsafe {
        host_note(if throwing {
            9.0
        } else if ok {
            2.0
        } else {
            0.0
        });
    }
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
