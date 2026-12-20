//! A zeroed allocation can only acquire a layout with a valid all-zero value.
//!
//! The allocator supplies zero bytes. On the managed heap the first typed
//! access must turn those bytes into values of the requested type. An
//! integer block can start with a zero in every slot, which the first
//! case checks by reading an `i32` before making any writes.
//!
//! A slice reference needs a non-null, aligned data pointer even when the
//! length is zero. Filling both parts of the reference with zero would
//! produce an invalid reference. Substituting an empty slice would invent
//! a pointer that was never stored.
//!
//! The second cast must therefore fail before the program can print a
//! fabricated length.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc_zeroed, dealloc, Layout};

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let layout = unsafe { Layout::from_size_align_unchecked(8, 4) };

    // A zeroed block read as numbers is fine: the zero of an `i32` is the byte zero, so the fill
    // has something to put there.
    let numbers = unsafe { alloc_zeroed(layout) };
    let words = numbers as *mut i32;
    print_i32(unsafe { *words });
    unsafe { dealloc(numbers, layout) };

    // The same bytes as a slice reference have no zero to be filled with.
    let block = unsafe { alloc_zeroed(layout) };
    let slices = block as *mut &'static [i32];
    print_usize(unsafe { *slices }.len());

    // Unreachable: the cast above throws.
    unsafe { dealloc(block, layout) };
    print_i32(999);
}
