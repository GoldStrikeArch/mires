//! Regression test for static/const interior-offset array provenance and
//! immutable constant backing-array hoisting (`hashbrown` `EMPTY_CTRL`,
//! interior `&ARRAY[i]` pointers, and `coretests::slice::test_const_from_ref`).

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;
use core::ptr::{self, NonNull};

#[repr(align(16))]
struct AlignedTags {
    tags: [u8; 16],
}

static STATIC_BYTES: [u8; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
const ALIGNED_TAGS: AlignedTags = AlignedTags { tags: [0xff; 16] };
const EMPTY_CTRL: NonNull<u8> =
    unsafe { NonNull::new_unchecked(&ALIGNED_TAGS.tags[0] as *const u8 as *mut u8) };
const INTERIOR_BYTE_PTR: *const u8 =
    unsafe { (&[1u8, 2, 3, 4, 5, 6, 7, 8][0] as *const u8).add(3) };
const INTERIOR_I32_PTR: *const i32 = &[100i32, 200, 300, 400][2];

const VALUE: &i32 = &77;
const SLICE_FROM_REF: &[i32] = core::slice::from_ref(VALUE);

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    // 1. `hashbrown`-style `EMPTY_CTRL` reads 8 and 16 bytes from a `*mut u8` const pointer.
    let ctrl = black_box(EMPTY_CTRL);
    let mut sum: u32 = 0;
    for i in 0..16 {
        sum += unsafe { *ctrl.as_ptr().add(i) } as u32;
    }
    print_u32(sum);
    let word = unsafe { ptr::read_unaligned(ctrl.as_ptr().cast::<u64>()) };
    print_bool(word == u64::MAX);
    print_bool(ptr::eq(ctrl.as_ptr(), black_box(EMPTY_CTRL).as_ptr()));

    // 2. Interior-offset constant byte pointer can step backwards and forwards within backing array.
    let bp = black_box(INTERIOR_BYTE_PTR);
    let b_prev = unsafe { *bp.sub(2) };
    let b_here = unsafe { *bp };
    let b_next = unsafe { *bp.add(4) };
    print_u32(b_prev as u32 * 100 + b_here as u32 * 10 + b_next as u32);

    // 3. Interior-offset constant i32 pointer preserves full backing array extent.
    let ip = black_box(INTERIOR_I32_PTR);
    let i_prev = unsafe { *ip.sub(2) };
    let i_here = unsafe { *ip };
    let i_next = unsafe { *ip.add(1) };
    print_i32(i_prev + i_here + i_next);

    // 4. Static byte slice baseline sanity check.
    print_u32(black_box(&STATIC_BYTES)[5] as u32);

    // 5. `const VALUE: &i32 = &77; const SLICE: &[i32] = from_ref(VALUE);` shares identity.
    print_i32(SLICE_FROM_REF[0]);
    print_bool(ptr::eq(black_box(VALUE), &black_box(SLICE_FROM_REF)[0]));
}
