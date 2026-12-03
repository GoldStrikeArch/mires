//! Regression for `BUG-UPSTREAM-005`:
//! - Fat slice raw pointer casts across different element sizes (`*const [u8] as *const [u16]`).
//! - Function pointer casts through thin raw pointers (`func as *const u8 as *const isize`).
//! - Constant `&str` vs CTFE-folded `*const u8` pointer identity under `fat_str`.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;

fn sample_fn() {}

const STR: &'static str = "hello";
const BSTR: &'static [u8; 5] = b"hello";

#[inline(never)]
fn other_casts() -> (*const u8, *const isize, *const u8, *const u8) {
    let c1 = sample_fn as *const u8;
    let c2 = c1 as *const isize;
    let c3 = STR as &str as *const str as *const u8;
    let c4 = BSTR as *const [u8] as *const [u16] as *const u8;
    (c1, c2, c3, c4)
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    let actual = black_box(other_casts());
    let expected = (
        sample_fn as *const u8,
        sample_fn as *const isize,
        STR as *const str as *const u8,
        BSTR as *const [u8] as *const u8,
    );
    assert_eq!(actual, expected);

    let slice_u8: *const [u8] = BSTR as *const [u8];
    let slice_u16: *const [u16] = black_box(slice_u8) as *const [u16];
    let back_u8: *const [u8] = slice_u16 as *const [u8];
    assert_eq!(back_u8 as *const u8, BSTR.as_ptr());

    print_u32(503);
}
