// Regression H3: Under `MIRES_WORLD2_RAW=1`, World-2 `recoverAddr` must recognize typed
// views, `.subarray(...)` subslices, chunk views (`as_chunks`), and scaled/byte-cast
// pointers over the linear heap across `ptr::copy_nonoverlapping`, overlapping `ptr::copy`,
// `offset_from`, and `dealloc`.
// env: MIRES_WORLD2_RAW=1

use std::alloc::{alloc, dealloc, Layout};
use std::hint::black_box;
use std::ptr;
use std::slice;

#[inline(never)]
unsafe fn copy_u32_subslice(dst: *mut u32, src: &[u32], count: usize) {
    ptr::copy_nonoverlapping(src.as_ptr(), dst, count);
}

#[inline(never)]
unsafe fn overlap_u32_in_subslice(buf: &mut [u32], dst_off: usize, count: usize) {
    let base = buf.as_mut_ptr();
    ptr::copy(base, base.add(dst_off), count);
}

#[inline(never)]
unsafe fn copy_u32_chunks(dst: *mut [u32; 2], src: &[[u32; 2]], count: usize) {
    ptr::copy_nonoverlapping(src.as_ptr(), dst, count);
}

#[inline(never)]
unsafe fn copy_scaled_bytes(dst: *mut u8, src: &[u32], byte_off: usize, byte_len: usize) {
    let p = (src.as_ptr() as *const u8).byte_add(byte_off);
    ptr::copy_nonoverlapping(p, dst, byte_len);
}

#[inline(never)]
unsafe fn copy_f64_subslice(dst: *mut f64, src: &[f64], count: usize) {
    ptr::copy_nonoverlapping(src.as_ptr(), dst, count);
}

pub fn show() {
    let u32_layout = Layout::array::<u32>(16).unwrap();
    let f64_layout = Layout::array::<f64>(8).unwrap();

    unsafe {
        let p_src = alloc(u32_layout) as *mut u32;
        let p_dst = alloc(u32_layout) as *mut u32;
        for i in 0..16usize {
            ptr::write(p_src.add(i), 0x1000_0000u32 + (i as u32) * 0x0101u32);
            ptr::write(p_dst.add(i), 0u32);
        }

        let (d_chunks, db_chunks) = {
            let src_slice = slice::from_raw_parts(p_src, 16);
            let sub = black_box(&src_slice[4..12]);
            copy_u32_subslice(p_dst.add(2), sub, 6);

            let (chunks, _) = src_slice[2..10].as_chunks::<2>();
            let d_chunks = chunks.as_ptr().offset_from(p_src.cast::<[u32; 2]>());
            let db_chunks = chunks.as_ptr().byte_offset_from(p_src.cast::<u8>());
            copy_u32_chunks(p_dst.add(8).cast::<[u32; 2]>(), chunks, 3);

            // Byte-cast + byte_add from a World-2 u32 subslice into p_dst[0..2].
            copy_scaled_bytes(p_dst as *mut u8, sub, 4, 8);
            (d_chunks, db_chunks)
        };

        // Overlapping copy within `p_src` via a mutable World-2 u32 subslice.
        let src_mut = slice::from_raw_parts_mut(p_src, 16);
        overlap_u32_in_subslice(black_box(&mut src_mut[2..10]), 2, 6);

        let dst_mut = slice::from_raw_parts_mut(p_dst, 16);
        let dst_hash = dst_mut
            .iter()
            .fold(0u32, |acc, &v| acc.wrapping_mul(31).wrapping_add(v));
        let ov_hash = src_mut[2..10]
            .iter()
            .fold(0u32, |acc, &v| acc.wrapping_mul(31).wrapping_add(v));

        // f64 typed view & subslice copy into World-1 stack array.
        let p_f64 = alloc(f64_layout) as *mut f64;
        for i in 0..8usize {
            ptr::write(p_f64.add(i), (i as f64 + 1.0) * 1.5);
        }
        let f64_mut = slice::from_raw_parts_mut(p_f64, 8);
        let mut stack_f64 = [0.0f64; 4];
        let f64_off = {
            let f64_sub = black_box(&f64_mut[2..6]);
            copy_f64_subslice(stack_f64.as_mut_ptr(), f64_sub, 4);
            f64_sub.as_ptr().offset_from(p_f64)
        };
        let f64_sum: f64 = stack_f64.iter().sum();

        println!(
            "chunks=({d_chunks},{db_chunks}) dst_hash={dst_hash:#x} ov_hash={ov_hash:#x} f64=({f64_off},{f64_sum:.1})"
        );

        dealloc(f64_mut.as_mut_ptr() as *mut u8, f64_layout);
        dealloc(dst_mut.as_mut_ptr() as *mut u8, u32_layout);
        dealloc(src_mut.as_mut_ptr() as *mut u8, u32_layout);
    }
}
