//! Regression test for `slice::rotate_left` and `slice::rotate_right` on large buffers, which
//! exercise `core::ptr::swap_nonoverlapping_bytes` and pointer `offset` over windowed `[u8; 4]`
//! chunk pointers (`{ $b, $o, $w }`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::vec::Vec;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let n: usize = 257;
    let mut v: Vec<i32> = (0..n as i32).collect();
    for &k in &[1usize, 7, 31, 64, 113, 199, 256] {
        v.rotate_left(k);
        let ok_left = v
            .iter()
            .enumerate()
            .all(|(i, &x)| x == ((i + k) % n) as i32);
        print_bool(ok_left);
        v.rotate_right(k);
        let ok_back = v.iter().enumerate().all(|(i, &x)| x == i as i32);
        print_bool(ok_back);
    }

    let mut w: Vec<u16> = (0..131u16).collect();
    w.rotate_left(47);
    print_u32(w[0] as u32);
    print_u32(w[130] as u32);
    w.rotate_right(47);
    print_u32(w[0] as u32);
    print_u32(w[130] as u32);
}
