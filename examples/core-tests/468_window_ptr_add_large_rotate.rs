//! Large slice `rotate_left`/`rotate_right` (window-slot `ptr::add` / `swap_nonoverlapping_chunks`)
//! and `Vec<[u8; 1024]>` growth strategy (1-byte array realloc backing).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::vec::Vec;
use core::hint::black_box;

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    // 1. Large i32 slice rotation exercising `swap_nonoverlapping_chunks` window-slot ptr::add.
    let mut v: Vec<i32> = (0..300).collect();
    v.rotate_left(black_box(137));
    print_i32(v[0]);
    print_i32(v[299]);
    v.rotate_right(black_box(137));
    print_i32(v[0]);
    print_i32(v[299]);

    // 2. Vec<[u8; 1024]> growth from cap 0 -> 4 -> 8 -> 16 (alloctests::vec::test_push_growth_strategy).
    let mut blocks: Vec<[u8; 1024]> = Vec::new();
    for i in 0..9u8 {
        let mut blk = [0u8; 1024];
        blk[0] = i;
        blk[1023] = i.wrapping_mul(3);
        blocks.push(blk);
    }
    print_usize(blocks.len());
    print_usize(blocks.capacity());
    let last = blocks.pop().unwrap();
    print_u32(u32::from(last[0]));
    print_u32(u32::from(last[1023]));
}
