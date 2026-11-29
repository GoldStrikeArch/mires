//! Regression test for `slice::as_chunks` and `slice::as_chunks_mut` over flat POD
//! scalar slices (stack arrays, `Vec<u8>` / `Uint8Array`, `Vec<u16>`), including
//! in-place chunk mutation, `as_flattened()`, pointer identity, and address equality.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::vec;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // 1. Stack [u8; 10] as_chunks::<4>() & as_chunks_mut::<4>().
    let mut stack = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    {
        let (chunks, rem) = stack.as_chunks::<4>();
        print_usize(chunks.len());
        print_usize(rem.len());
        print_i32((chunks[0][0] + chunks[1][3]) as i32);
        print_bool(core::ptr::eq(chunks.as_ptr().cast::<u8>(), stack.as_ptr()));
        print_bool(chunks.as_ptr().addr() == stack.as_ptr().addr());
        print_bool(chunks.as_flattened() == &stack[..8]);
    }
    {
        let (chunks_mut, rem_mut) = stack.as_chunks_mut::<4>();
        chunks_mut[0][2] = 33;
        chunks_mut[1] = [50, 60, 70, 80];
        rem_mut[1] = 100;
    }
    print_i32(stack[2] as i32);
    print_i32(stack[5] as i32);
    print_i32(stack[9] as i32);

    // 2. Heap zeroed Vec<u8> (TypedArray-backed) as_chunks_mut::<4>().
    let mut heap_bytes = vec![0u8; 10];
    for (i, b) in heap_bytes.iter_mut().enumerate() {
        *b = (i as u8) + 1;
    }
    {
        let (chunks, rem) = heap_bytes[1..].as_chunks_mut::<4>();
        print_usize(chunks.len());
        print_usize(rem.len());
        chunks[0][1] = 88;
        chunks[1] = [11, 22, 33, 44];
    }
    print_i32(heap_bytes[2] as i32);
    print_i32(heap_bytes[7] as i32);

    // 3. Heap Vec<u16> as_chunks::<2>() + zero-chunk slice.
    let heap_u16 = vec![100u16, 200, 300, 400, 500];
    let (c16, r16) = heap_u16.as_chunks::<2>();
    print_usize(c16.len());
    print_i32((c16[1][0] + r16[0]) as i32);

    let short = [7u8, 8];
    let (empty_c, full_r) = short.as_chunks::<4>();
    print_usize(empty_c.len());
    print_usize(full_r.len());
}
