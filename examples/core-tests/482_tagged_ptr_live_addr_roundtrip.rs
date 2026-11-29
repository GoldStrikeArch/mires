//! Regression test for lazy live-address provenance recovery (`resolve_addr`),
//! low-bit pointer tagging (`ptr as usize | 1`, `& !1`), `Bytes::from_owner`-style
//! erased offset-0 prefix casts (`*mut Owned -> *mut () -> *mut AtomicUsize`), and
//! byte `copy_nonoverlapping` into fresh heap allocations (`indexmap` `clone_from_impl`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, dealloc, Layout};
use alloc::boxed::Box;
use alloc::vec;
use core::ptr;
use core::sync::atomic::{AtomicUsize, Ordering};

#[repr(C)]
struct Owned {
    ref_cnt: AtomicUsize,
    owner: [u8; 7],
}

fn tag_ptr<T>(p: *mut T) -> *mut () {
    ((p as usize) | 1) as *mut ()
}

fn untag_ptr<T>(p: *mut ()) -> *mut T {
    ((p as usize) & !1) as *mut T
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // 1. 2-byte-aligned heap byte buffer low-bit pointer tagging (`Bytes::from(Vec<u8>)` KIND_VEC = 1).
    let l5 = Layout::from_size_align(5, 2).unwrap();
    let raw = unsafe { alloc(l5) };
    unsafe {
        for i in 0..5 {
            *raw.add(i) = ((i + 1) * 10) as u8;
        }
    }
    let tagged: *mut () = tag_ptr(raw);
    print_usize((tagged as usize) & 1);
    let recovered: *mut u8 = untag_ptr(tagged);
    let mid = unsafe { recovered.add(2) };
    let off = unsafe { mid.offset_from(recovered) };
    print_i32(off as i32);
    unsafe { *mid = 99 };
    print_i32(unsafe { *recovered } as i32);
    print_i32(unsafe { *recovered.add(2) } as i32);
    unsafe { dealloc(recovered, l5) };

    // 2. Single-byte 2-byte-aligned allocation (tagged address hits one-past-the-end `base + 1 == end`).
    let l1 = Layout::from_size_align(1, 2).unwrap();
    let p1 = unsafe { alloc(l1) };
    unsafe { *p1 = 77 };
    let t1 = ((p1 as usize) | 1) as *mut u8;
    let r1 = ((t1 as usize) & !1) as *mut u8;
    print_i32(unsafe { *r1 } as i32);
    unsafe { dealloc(r1, l1) };

    // 3. Large (>4 KiB) heap allocation interior address round-trip.
    let mut big = vec![0u8; 6000];
    big[5000] = 42;
    let big_addr = (big.as_ptr() as usize) + 5000;
    let big_ptr = big_addr as *const u8;
    print_i32(unsafe { *big_ptr } as i32);
    drop(big);

    // 4. Box<u32> and stack [u32; 4] tagged pointer round-trip.
    let b = Box::new(1234u32);
    let bp = Box::into_raw(b);
    let bt = tag_ptr(bp);
    let br: *mut u32 = untag_ptr(bt);
    unsafe { *br += 6 };
    let b2 = unsafe { Box::from_raw(br) };
    print_i32(*b2 as i32);

    let mut arr = [100u32, 200, 300, 400];
    let ap = unsafe { arr.as_mut_ptr().add(2) };
    let at = ((ap as usize) | 1) as *mut u32;
    let ar = ((at as usize) & !1) as *mut u32;
    unsafe { *ar += 5 };
    print_i32(arr[2] as i32);

    // 5. Type-erased `#[repr(C)]` struct offset-0 prefix recovery (`Bytes::from_owner`).
    let owned = Box::into_raw(Box::new(Owned {
        ref_cnt: AtomicUsize::new(1),
        owner: [1, 2, 3, 4, 5, 6, 7],
    })) as *mut ();
    let prev = unsafe { (*owned.cast::<AtomicUsize>()).fetch_add(1, Ordering::Relaxed) };
    let after = unsafe { (*owned.cast::<AtomicUsize>()).fetch_sub(1, Ordering::Relaxed) };
    print_usize(prev);
    print_usize(after);
    let full = unsafe { Box::<Owned>::from_raw(owned.cast()) };
    print_i32(full.owner[6] as i32);
    drop(full);

    // 6. Byte `copy_nonoverlapping` into fresh heap block marks initialized (`indexmap`).
    let layout = Layout::from_size_align(28, 8).unwrap();
    let dst = unsafe { alloc(layout) };
    let ctrl_src = [0xffu8; 12];
    unsafe {
        ptr::copy_nonoverlapping(ctrl_src.as_ptr(), dst.add(16), 12);
        *(dst as *mut u32) = 0x11223344;
        let w = (dst.add(16) as *const u64).read_unaligned();
        print_i32(if w == u64::MAX { 1 } else { 0 });
        print_i32(*(dst as *const u32) as i32);
        dealloc(dst, layout);
    }
}
