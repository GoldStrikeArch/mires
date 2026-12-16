//! Regression guard for rustc 1.100–1.102 `alloc` changes (`Box<str>::clone`, `Box::map`,
//! `Box::from(&CStr)`, `Box<CStr>::clone`, `Box::from(&[T])`): verifies functional correctness
//! and ensures none of these paths pull raw `__rust_alloc` / `__rust_dealloc` or break Tier-A
//! (`typed_heap_enabled`, `native_vec_enabled`, `native_string_enabled`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::CStr;
use core::hint::black_box;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // Box<str> from &str + Clone (patched off Box::clone_from_ref_in)
    let bs: Box<str> = Box::from(black_box("mires-tier-a"));
    let bs2 = bs.clone();
    print_str(&bs);
    print_str(&bs2);
    print_bool(bs == bs2);

    // Box<[u32]> from &[u32] + Clone
    let slice: &[u32] = black_box(&[10, 20, 30, 40]);
    let ba: Box<[u32]> = Box::from(slice);
    let ba2 = ba.clone();
    print_u32(ba[0] + ba2[3]);

    // Box::map same-layout reuse & different-layout reallocate (patched onto ManagedDealloc)
    let mapped_same = Box::map(black_box(Box::new(7u32)), |x| x + 35);
    print_u32(*mapped_same);
    let mapped_wider = Box::map(black_box(Box::new(11u32)), |x| (u64::from(x) * 3, x + 1));
    print_u32(mapped_wider.0 as u32 + mapped_wider.1);

    // Box<CStr> from &CStr + Clone (patched off Box::clone_from_ref_in)
    let cs: Box<CStr> = Box::from(black_box(c"hello-cstr"));
    let cs2 = cs.clone();
    print_usize(cs.to_bytes().len());
    print_bool(cs == cs2);

    // Live Vec + String alongside Box ops to prove native_vec & native_string stay active.
    let mut v: Vec<u32> = Vec::new();
    v.push(black_box(1));
    v.push(black_box(2));
    v.push(black_box(3));
    let mut s = String::from(black_box("ok:"));
    s.push_str(&bs2);
    print_usize(v.len());
    print_str(&s);
}
