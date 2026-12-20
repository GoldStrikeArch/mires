//! Both indirect calls lose their cleanup edge under the C ABI. The unwind
//! diagnostics must distinguish the function pointer's ABI from the method's.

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

extern "C" fn middle(throwing: bool) {
    unsafe { host_note(if throwing { -1.0 } else { 2.0 }) };
}

trait Act {
    extern "C" fn act(&self, throwing: bool);
}

struct Actor;

impl Act for Actor {
    extern "C" fn act(&self, throwing: bool) {
        unsafe { host_note(if throwing { -1.0 } else { 2.0 }) };
    }
}

/// The pointer's ABI determines whether the caller keeps its cleanup edge.
#[unsafe(no_mangle)]
pub fn guarded_pointer(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    let f: extern "C" fn(bool) = black_box(middle);
    f(throwing);
    3
}

/// The method's ABI must survive dispatch through a trait object.
#[unsafe(no_mangle)]
pub fn guarded_dyn(throwing: bool) -> u32 {
    let _guard = Guard(1.0);
    let actor: &dyn Act = black_box(&Actor);
    actor.act(throwing);
    3
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
