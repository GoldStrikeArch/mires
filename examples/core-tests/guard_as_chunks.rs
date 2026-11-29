//! Regression test for `slice::as_chunks` on flat POD scalar slices (`[i32]` -> `[[i32; 2]]`).
//!
//! Previously pinned as an abort guard while `__rt.chunk_slice` rejected flat scalar buffers; now
//! `__rt.chunk_slice` exposes zero-copy / live-aliasing chunk views over flat POD scalar buffers
//! while still refusing non-scalar struct/pointer slices.

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let values = [1i32, 2, 3, 4, 5];
    print_usize(values.len());

    let (chunks, rest) = values.as_chunks::<2>();

    print_usize(chunks.len());
    print_usize(rest.len());
    print_i32(chunks[0][0]);
}
