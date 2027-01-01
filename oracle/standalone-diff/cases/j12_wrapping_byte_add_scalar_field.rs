// Regression R06: `wrapping_byte_add(n).wrapping_byte_sub(n)` on a scalar field of a non-PodFlat
// struct must defer out-of-field checks lazily so round-tripping back to offset 0 succeeds.

use std::hint::black_box;

#[repr(C)]
struct NonPod {
    a: u32,
    tag: String,
}

#[inline(never)]
fn roundtrip_add_sub(p: *mut u32, n: usize) -> *mut u32 {
    p.wrapping_byte_add(n).wrapping_byte_sub(n)
}

#[inline(never)]
fn force_byte_view(x: &u32) -> u8 {
    unsafe { *(x as *const u32 as *const u8) }
}

pub fn show() {
    let mut s = black_box(NonPod {
        a: 10,
        tag: String::from("hi"),
    });
    let b0 = force_byte_view(&s.a);
    let q = roundtrip_add_sub(&mut s.a, black_box(16));
    unsafe {
        *q += 5;
    }
    println!("a={} b0={b0} tag={}", s.a, s.tag);
}
