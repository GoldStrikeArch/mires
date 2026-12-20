//! The managed heap must reject a cast through a pointer to a freed block.
//!
//! Dropping the allocation record alone would make a stale pointer look like
//! a pointer to an untracked buffer. The runtime keeps a marker on the old
//! buffer so that looking up its allocation can still identify the error.
//!
//! The first cast and read show that the block is live and holds the value
//! written through the typed pointer. The second cast goes through the
//! original byte pointer after `dealloc`.
//!
//! This negative test exercises the cast's liveness check. It makes no
//! guarantee about detecting arbitrary dangling pointer dereferences.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, dealloc, Layout};

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let layout = unsafe { Layout::from_size_align_unchecked(4, 4) };
    let block = unsafe { alloc(layout) };

    let word = block as *mut i32;
    unsafe { *word = 5 };
    print_i32(unsafe { *word });

    unsafe { dealloc(block, layout) };

    // The block is gone, and the cast through a pointer into it says so.
    // `black_box` keeps MIR GVN from reusing the result of the cast before deallocation.
    let again = core::hint::black_box(block) as *mut i32;
    print_i32(unsafe { *again });

    // Unreachable: the cast above throws.
    print_i32(999);
}
