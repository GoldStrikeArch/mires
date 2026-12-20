//! The first raw pointer only initializes a box. The second case compares
//! two live allocations before boxing them. That address comparison affects
//! the sum, so preserving contents alone is insufficient.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, Layout};
use alloc::boxed::Box;

/// The whitelisted shape: alloc, re-type, init through the raw view, one box transmute.
#[inline(never)]
fn whitelisted_box_view() -> u32 {
    unsafe {
        let raw = alloc(Layout::new::<u32>()) as *mut u32;
        *raw = 41;
        let boxed: Box<u32> = core::mem::transmute(raw);
        *boxed + 1
    }
}

/// The addresses are compared while both objects are live. The comparison
/// contributes to the sum returned by the function.
#[inline(never)]
fn guarded_box_views() -> u32 {
    unsafe {
        let first = alloc(Layout::new::<u32>()) as *mut u32;
        let second = alloc(Layout::new::<u32>()) as *mut u32;
        *first = 5;
        *second = 9;
        let distinct = (first != second) as u32;
        let a: Box<u32> = core::mem::transmute(first);
        let b: Box<u32> = core::mem::transmute(second);
        *a + *b + distinct
    }
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    print_u32(whitelisted_box_view());
    print_u32(guarded_box_views());
}
