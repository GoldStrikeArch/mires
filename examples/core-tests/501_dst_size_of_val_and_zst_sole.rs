//! Regression for `BUG-UPSTREAM-002` and `BUG-UPSTREAM-003`:
//! - `size_of_val` on custom DST structs with trailing prefix padding before the unsized tail
//!   must use the unpadded tail field offset, not the rounded prefix `layout.size`.
//! - Single-field DST structs wrapping a ZST slice (`&Fat<[Bar]>`) must project `&x.ptr` safely
//!   without dereferencing `undefined["ptr"]`.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;
use core::mem;

#[allow(dead_code)]
struct PaddedDst<T: ?Sized> {
    a: i64,
    b: bool,
    c: T,
}

#[derive(Copy, Clone, PartialEq, Eq)]
struct Bar;

struct Fat<T: ?Sized> {
    ptr: T,
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    // BUG-UPSTREAM-002: PaddedDst<i32> has a@0..8, b@8..9, c@12..16 => total 16 (not 24).
    let foo: &PaddedDst<i32> = black_box(&PaddedDst {
        a: 1,
        b: false,
        c: 2i32,
    });
    let foo_dyn: &PaddedDst<dyn Send> = black_box(foo);
    assert_eq!(mem::size_of_val(foo), 16);
    assert_eq!(mem::size_of_val(foo_dyn), 16);
    assert_eq!(mem::size_of_val(foo), mem::size_of_val(foo_dyn));

    let foo_u8: &PaddedDst<[u8; 3]> = black_box(&PaddedDst {
        a: 9,
        b: true,
        c: [1, 2, 3],
    });
    let foo_slice: &PaddedDst<[u8]> = black_box(foo_u8);
    assert_eq!(mem::size_of_val(foo_u8), mem::size_of_val(foo_slice));
    assert_eq!(foo_slice.c.len(), 3);
    assert_eq!(foo_slice.c[2], 3);

    // BUG-UPSTREAM-003: Single-field DST struct with ZST slice element.
    let f: Fat<[Bar; 3]> = Fat {
        ptr: [Bar, Bar, Bar],
    };
    let f_dst: &Fat<[Bar]> = black_box(&f);
    assert_eq!(f_dst.ptr.len(), 3);
    assert_eq!(mem::size_of_val(f_dst), 0);
    let slice: &[Bar] = &f_dst.ptr;
    assert_eq!(slice.len(), 3);
    assert!(slice[1] == Bar);

    print_u32(501);
}
