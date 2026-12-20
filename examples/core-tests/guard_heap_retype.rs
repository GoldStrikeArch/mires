//! A cast must preserve earlier writes or fail before producing a value.
//!
//! The first cast asks a fresh managed allocation for storage for four `i32`
//! elements. After the write, a second cast asks for two `i64` elements in
//! the same space. Simply replacing the element storage would lose the
//! first write.
//!
//! The static types of the pointers cannot tell the runtime whether a block
//! has already been initialized. This fixture deliberately uses the original
//! byte pointer for both casts so the runtime must check the allocation
//! behind it.
//!
//! This is a negative test for the managed heap. The first printed value
//! confirms that the original write succeeded. The second load must never
//! produce an answer from uninitialized bytes.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, dealloc, Layout};

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let layout = unsafe { Layout::from_size_align_unchecked(16, 4) };
    let block = unsafe { alloc(layout) };

    // The first cast retypes the block: sixteen bytes become four `i32`s.
    let words = block as *mut i32;
    unsafe { *words = 7 };
    print_i32(unsafe { *words });

    // The second asks for the same bytes as two `i64`s. The block is no longer fresh.
    let wide = block as *mut i64;
    print_i64(unsafe { *wide });

    // Unreachable: the cast above throws.
    unsafe { dealloc(block, layout) };
    print_i32(999);
}
