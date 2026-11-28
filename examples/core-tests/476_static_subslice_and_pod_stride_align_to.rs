//! Regression test for `coretests::slice` fixes:
//! 1. Static single-element sub-slice (`from_raw_parts(&FANCY, 1)`).
//! 2. Distinct-size multi-byte POD `align_to` / `align_to_mut` (`U64` <-> `U64U64U32`).
//! 3. `slice::align_to` empty-mid alignment across offsets (`erase` / `ptr_addr` on unsized slices).
//! 4. Zero-length array unsizing `&[i32; 0]` -> `&[i32]` slice equality (`slice_index::*`).
//! 5. `Vec<[usize; 4]>::rotate_right` across swap/memmove/gcd paths (`brute_force_rotate_test_1`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::vec::Vec;
use core::hint::black_box;
use core::ptr;

static FANCY: i32 = 42;
static FANCY_SLICE: &[i32] = unsafe { core::slice::from_raw_parts(&FANCY, 1) };

#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq)]
struct U64(u64);

#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq)]
struct U64U64U32(u64, u64, u32);

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    // 1. Static single-element sub-slice.
    print_i32(black_box(FANCY_SLICE)[0]);
    print_bool(ptr::eq(black_box(&FANCY), &black_box(FANCY_SLICE)[0]));

    // 2. Distinct-size multi-byte POD `align_to` / `align_to_mut`.
    let mut src = black_box([
        U64(1),
        U64(2),
        U64(3),
        U64(4),
        U64(5),
        U64(6),
    ]);
    let (pre, mid, suf) = unsafe { src.align_to::<U64U64U32>() };
    print_usize(pre.len() * 100 + mid.len() * 10 + suf.len());
    print_u64(mid[0].0 + mid[0].1);
    let (_, mid_mut, _) = unsafe { src.align_to_mut::<U64U64U32>() };
    mid_mut[0].0 = 100;
    print_u64(src[0].0);

    // 3. `align_to::<u32>()` empty-mid alignment across offsets under `-O`.
    let ints = black_box([1i32, 2, 3, 4, 5, 6, 7]);
    let mut aligned_ok = true;
    for offset in 0..4 {
        let (_, mid, _) = unsafe { ints[offset..offset + 1].align_to::<u32>() };
        if mid.as_ptr().addr() % core::mem::align_of::<u32>() != 0 {
            aligned_ok = false;
        }
    }
    print_bool(aligned_ok);

    // 4. Zero-length `[i32; 0]` unsizing to `&[i32]` compared via slice `PartialEq`.
    let arr = black_box([0i32, 1, 2, 3, 4, 5]);
    let empty_arr: [i32; 0] = [];
    let empty_slice: &[i32] = &empty_arr;
    print_bool(&arr[6..] == empty_slice);
    print_bool(arr.get(6..6) == Some(empty_slice));

    // 5. `Vec<[usize; 4]>::rotate_right` hitting `ptr_rotate_swap` (`len >= 24`).
    let mut rotate_ok = true;
    for len in [1usize, 7, 17, 24, 29] {
        for shift in [0usize, 1, len / 2, len - 1] {
            let mut v: Vec<[usize; 4]> = Vec::with_capacity(len);
            for i in 0..len {
                v.push([i, i + 100, i + 200, i + 300]);
            }
            v[..].rotate_right(shift);
            for (i, row) in v.iter().enumerate() {
                let want = (len + i - shift) % len;
                if row[0] != want || row[3] != want + 300 {
                    rotate_ok = false;
                }
            }
        }
    }
    print_bool(rotate_ok);
}
