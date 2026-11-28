//! Regression test for `loop_opt::smi_ize_counted_loop_steps` soundness:
//! Member bounds (`.len`, `.$l`, `.length`) can exceed `i32::MAX` (`0x7fff_ffff`) for ZST slices
//! (`&[(); usize::MAX]`) or user structs with `len: u32` fields. Smi-izing `i = i + 1 >>> 0` to
//! `i = i + 1 | 0` without proving `bound <= 0x7fff_ffff` (or an unconditional non-ZST buffer index)
//! overflows `0x7fff_ffff + 1 | 0` to `-2147483648` and causes an infinite loop under `release-speed`.

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;

struct Header {
    len: u32,
    length: u32,
}

#[inline(never)]
fn count_across_i31_boundary(h: &Header) -> u32 {
    let mut i = black_box(0x7fff_fffdu32);
    let mut steps = 0u32;
    while i < h.len {
        steps += 1;
        i = i.wrapping_add(1);
    }
    let mut j = black_box(0x7fff_fffeu32);
    while j < h.length {
        steps += 10;
        j = j.wrapping_add(1);
    }
    steps
}

#[inline(never)]
fn count_zst_slice_tail(s: &[()]) -> u32 {
    let mut i = black_box(0x7fff_fffcu32 as usize);
    let mut n = 0u32;
    while i < s.len() {
        n += 1;
        i += 1;
    }
    n
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    let h = black_box(Header {
        len: 0x8000_0003,
        length: 0x8000_0002,
    });
    print_u32(count_across_i31_boundary(&h));

    let zst_slice: &[()] = black_box(unsafe {
        core::slice::from_raw_parts(core::ptr::NonNull::<()>::dangling().as_ptr(), 0x8000_0002)
    });
    print_u32(count_zst_slice_tail(zst_slice));
}
