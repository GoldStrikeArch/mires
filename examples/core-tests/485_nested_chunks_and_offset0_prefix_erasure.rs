//! Regression test for Wave 2 Root 2 edge cases surfaced by upstream crates:
//! 1. Nested `slice::as_chunks::<4>()` -> `.as_chunks::<2>()` and `as_chunks_mut` (`encoding_rs`).
//! 2. Offset-0 strict prefix erasure to `*mut ()` and recovery via `thin` (`Bytes::from_owner`).
//! 3. Strict-provenance `null_mut::<u8>().wrapping_add((128 << 5) | 1).cast::<Big>()` (`BytesMut`).
//! 4. Zero-length slice & `ptr::eq` against a freed allocation + `without_provenance` (`Bytes`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use alloc::vec;
use core::hint::black_box;
use core::ptr;
use core::slice;
use core::sync::atomic::{AtomicUsize, Ordering};

#[repr(C)]
struct OwnedBox {
    ref_cnt: AtomicUsize,
    tag: u32,
    extra: u64,
}

#[repr(C)]
struct BigHeader {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // 1. Nested `as_chunks::<4>()` -> `.as_chunks::<2>()` (read + in-place mutation).
    let src = black_box(vec![
        1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    ]);
    let mut dst = black_box(vec![0u16; 16]);
    {
        let (src_4, _) = src.as_chunks::<4>();
        let (src_2x4, _) = src_4.as_chunks::<2>();
        let (dst_4, _) = dst.as_chunks_mut::<4>();
        let (dst_2x4, _) = dst_4.as_chunks_mut::<2>();
        for (s, d) in src_2x4.iter().zip(dst_2x4.iter_mut()) {
            for k in 0..2 {
                for j in 0..4 {
                    d[k][j] = (s[k][j] as u16) * 10;
                }
            }
        }
    }
    print_i32((dst[0] + dst[7] + dst[15]) as i32);

    // 2. Offset-0 strict prefix erasure to `*mut ()` (`Bytes::from_owner` pattern).
    let owned = Box::into_raw(Box::new(OwnedBox {
        ref_cnt: AtomicUsize::new(3),
        tag: 99,
        extra: 1234,
    }));
    let erased: *mut () = black_box(owned.cast::<()>());
    let rc_ptr: *const AtomicUsize = black_box(erased.cast::<AtomicUsize>());
    let prev = unsafe { (*rc_ptr).fetch_add(2, Ordering::SeqCst) };
    print_i32(prev as i32);
    let owned_back = unsafe { Box::from_raw(erased.cast::<OwnedBox>()) };
    print_i32(owned_back.ref_cnt.load(Ordering::SeqCst) as i32);
    print_i32(owned_back.tag as i32);
    drop(owned_back);

    // 3. Provenance-less packed integer pointer colliding with synthetic base `4096 + 1 = 4097`.
    let live_anchor = Box::new(0x1234_5678u64);
    let _anchor_addr = black_box(&*live_anchor as *const u64 as usize);
    let packed: *mut BigHeader =
        black_box(ptr::null_mut::<u8>().wrapping_add((128usize << 5) | 1)).cast::<BigHeader>();
    print_i32(((packed as usize) >> 5) as i32);
    print_i32(((packed as usize) & 1) as i32);
    drop(live_anchor);

    // 4. Zero-length slice over freed dangling pointer + `without_provenance` `ptr::eq`.
    let v = black_box(vec![7u8; 64]);
    let start = v.as_ptr();
    let end = start.wrapping_add(64);
    let start_addr = start as usize;
    let end_addr = end as usize;
    drop(v);
    let detached_start = ptr::null::<u8>().wrapping_add(start_addr);
    let detached_end = ptr::null::<u8>().wrapping_add(end_addr);
    let empty_s = unsafe { slice::from_raw_parts(detached_start, 0) };
    let empty_e = unsafe { slice::from_raw_parts(detached_end, 0) };
    let empty_orig = unsafe { slice::from_raw_parts(start, 0) };
    print_bool(ptr::eq(empty_s.as_ptr(), start));
    print_bool(ptr::eq(empty_e.as_ptr(), end));
    print_bool(ptr::eq(empty_orig.as_ptr(), start));
}
