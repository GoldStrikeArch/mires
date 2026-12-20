//! `ref mut rest @ ..` borrows the tail of the original array. A write through
//! the pattern must reach that array for both a local and a borrowed array.
//! A shared borrow of a fresh array provides the read-only control.
#![no_std]
#![no_main]
#[path = "prelude.rs"]
mod prelude;
use core::hint::black_box;
use prelude::*;

#[inline(never)]
fn local() -> u32 {
    let mut c = black_box([1u32, 2, 3]);
    let [_first, ref mut rest @ ..] = c;
    rest[1] = 99;
    c[2]
}

#[inline(never)]
fn through_reference(c: &mut [u32; 3]) -> u32 {
    let [_first, rest @ ..] = c;
    rest[1] = 99;
    c[2]
}

#[inline(never)]
fn read_only(c: &[u32; 3]) -> u32 {
    let [_first, rest @ ..] = c;
    rest[1]
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    print_u32(local());
    let mut a = black_box([1u32, 2, 3]);
    print_u32(through_reference(&mut a));
    print_u32(read_only(&black_box([1u32, 2, 3])));
}
