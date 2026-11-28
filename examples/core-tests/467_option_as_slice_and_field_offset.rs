//! `Option::<T>::as_slice` / `as_mut_slice` across scalar, byte, and equal-size tagged-enum
//! (`Option<String>`) layouts, plus `slice::from_ref` on a struct field and `Vec<StructStartingWithU8>`.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::string::String;
use alloc::vec::Vec;
use core::hint::black_box;
use core::slice;

struct Holder {
    buf: [u8; 4],
    pos: u8,
}

#[repr(C)]
struct StartsWithU8 {
    tag: u8,
    val: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    // 1. Option<i32> (offset 4)
    let mut opt_i = black_box(Some(42i32));
    print_i32(opt_i.as_slice()[0]);
    opt_i.as_mut_slice()[0] = 99;
    print_i32(opt_i.unwrap());
    print_usize(black_box(None::<i32>).as_slice().len());

    // 2. Option<u8> (offset 1)
    let mut opt_b = black_box(Some(7u8));
    print_u32(u32::from(opt_b.as_slice()[0]));
    opt_b.as_mut_slice()[0] = 55;
    print_u32(u32::from(opt_b.unwrap()));
    print_usize(black_box(None::<u8>).as_slice().len());

    // 3. Option<String> (offset 0, equal-size tagged enum)
    let opt_s = black_box(Some(String::from("hello")));
    print_str(&opt_s.as_slice()[0]);
    print_usize(black_box(None::<String>).as_slice().len());

    // 4. slice::from_ref on a struct field (`pod_window_slot` for string-keyed field slots)
    let h = black_box(Holder {
        buf: [11, 22, 33, 44],
        pos: 4,
    });
    let s = slice::from_ref(&h.buf);
    print_u32(u32::from(s[0][2]) + u32::from(h.pos));

    // 5. Vec<StartsWithU8> alloc + grow (`pod_unproject_or` for u8 -> StructStartingWithU8)
    let mut v = Vec::new();
    for i in 0..10u32 {
        v.push(StartsWithU8 {
            tag: i as u8,
            val: i * 10,
        });
    }
    print_u32(u32::from(v[7].tag) + v[7].val);
}
