//! Empty `Vec<[T; N]>` deref (`chunk_slice` on dangling numeric pointer with `len == 0`)
//! and `map_windows`-style array-element slice comparisons.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    let empty_a: Vec<[char; 2]> = black_box(Vec::new());
    let empty_b: Vec<[char; 2]> = black_box(Vec::new());
    print_u32(u32::from(empty_a == empty_b));
    print_usize(empty_a.as_slice().len());

    let pairs: Vec<[char; 2]> = black_box(vec![['a', 'b'], ['b', 'c']]);
    print_usize(pairs.as_slice().len());
    print_u32(u32::from(pairs[0][0]));
    print_u32(u32::from(pairs[1][1]));
}
