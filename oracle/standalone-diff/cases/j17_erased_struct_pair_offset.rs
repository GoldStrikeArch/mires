// Regression R11: `*const u32 -> *const Pair32 -> add(2) -> *const () -> *const u32`
// must preserve element/byte `offset_from` and dereference value across type erasure.

use std::hint::black_box;

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair32 {
    a: u32,
    b: u32,
}

#[inline(never)]
fn erase_pair(p: *const Pair32) -> *const () {
    p.cast()
}

#[inline(never)]
fn unerase_u32(p: *const ()) -> *const u32 {
    p.cast()
}

pub fn show() {
    let arr = black_box([10u32, 20, 30, 40, 50, 60]);
    let p0 = arr.as_ptr();
    unsafe {
        let p_sp = p0.cast::<Pair32>().add(2);
        let back = unerase_u32(erase_pair(p_sp));
        println!(
            "d={} db={} val={}",
            back.offset_from(p0),
            back.byte_offset_from(p0),
            *back
        );
    }
}
