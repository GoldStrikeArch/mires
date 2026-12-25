//! Exercise both sides of the short-copy cutoff with nonzero source offsets,
//! spare capacity for cloning, and an extension that must grow its destination.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;

use alloc::vec::Vec;
use core::hint::black_box;
use prelude::print_bool;

#[inline(never)]
fn check(n: usize) -> bool {
    let mut source: Vec<u16> = (0..n + 4).map(|i| 0xfe00 + i as u16).collect();
    let mut part = Vec::with_capacity(n + 8);
    part.extend_from_slice(&source[2..n + 2]);
    let snapshot = part.clone();

    let mut joined = Vec::with_capacity(1);
    joined.push(0xabcd);
    joined.extend_from_slice(&source[2..n + 2]);
    source.fill(0);
    part.fill(0);

    snapshot.len() == n
        && joined.len() == n + 1
        && joined[0] == 0xabcd
        && (0..n).all(|i| snapshot[i] == 0xfe02 + i as u16 && joined[i + 1] == snapshot[i])
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    for n in [0, 1, 2, 3, 31, 32, 33, 65] {
        print_bool(check(black_box(n)));
    }
}
