//! Inlining can fold a round trip from the allocation's byte pointer to an
//! element pointer and back. The length passed to `compare_bytes` still counts
//! bytes. Treating it as an element count can overrun a full buffer or include
//! stale values from spare capacity.

#![no_std]
#![no_main]
#![feature(core_intrinsics)]
#![allow(internal_features)]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, dealloc, Layout};
use alloc::vec::Vec;
use core::intrinsics::compare_bytes;

/// A heap block of `values.len()` `u16`s, filled, and the `*mut u8` it was allocated as.
fn block(values: &[u16]) -> (*mut u8, Layout) {
    let layout = Layout::array::<u16>(values.len()).unwrap();
    unsafe {
        let bytes = alloc(layout);
        let words = bytes as *mut u16;
        for (index, value) in values.iter().enumerate() {
            words.add(index).write(*value);
        }
        (bytes, layout)
    }
}

#[inline(never)]
fn same_bytes(a: *const u8, b: *const u8, count: usize) -> bool {
    unsafe { compare_bytes(a, b, count) == 0 }
}

#[inline(never)]
fn equal_units(a: &[u16], b: &[u16]) -> bool {
    a == b
}

#[inline(never)]
fn equal_words(a: &[u32], b: &[u32]) -> bool {
    a == b
}

/// A vector of exactly `values.len()` capacity.
fn exact(values: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(values.len());
    out.extend_from_slice(values);
    out
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let (a, a_layout) = block(&[0x6f, 0x72]);
    let (b, b_layout) = block(&[0x6f, 0x72]);
    let (c, c_layout) = block(&[0x6f, 0x78]);
    print_bool(same_bytes(a, b, 4));
    print_bool(same_bytes(a, c, 4));
    print_bool(same_bytes(a, c, 2));
    unsafe {
        dealloc(a, a_layout);
        dealloc(b, b_layout);
        dealloc(c, c_layout);
    }

    // Capacity equal to the length: the byte count used to run off the end of the block.
    let or = exact(&[0x6f, 0x72]);
    print_bool(equal_units(&or, &exact(&[0x6f, 0x72])));
    print_bool(equal_units(&or, &exact(&[0x6f, 0x78])));
    print_bool(or == exact(&[0x6f, 0x72]));

    // Spare capacity, one with a stale element left behind past its length: only the first `len`
    // elements may be compared.
    let mut stale: Vec<u16> = Vec::with_capacity(4);
    stale.extend_from_slice(&[1, 2, 9]);
    stale.pop();
    let mut fresh: Vec<u16> = Vec::with_capacity(4);
    fresh.extend_from_slice(&[1, 2]);
    print_bool(equal_units(&stale, &fresh));
    print_bool(stale == fresh);

    let mut words: Vec<u32> = Vec::with_capacity(3);
    words.extend_from_slice(&[7, 8, 9]);
    words.truncate(2);
    print_bool(equal_words(&words, &[7, 8]));
    print_bool(equal_words(&words, &[7, 9]));
}
