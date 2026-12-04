//! Non-POD aggregate storage viewed as a byte slice must fail closed loudly (MIRES-007).
//!
//! Primitive integer, float, `char`, and zero-padding POD buffers support aliasing little-endian
//! byte views, whereas non-POD aggregate storage with padding holes
//! (`#[repr(C)] struct Padded { a: u8, b: u32 }`) has no flat byte representation. Building a
//! non-empty byte slice over such storage via `slice::from_raw_parts` (or `align_to::<u8>()`)
//! must abort with a registered runtime error rather than silently returning JavaScript objects
//! or `undefined`.

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;
use core::slice;

#[repr(C)]
struct Padded {
    a: u8,
    b: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    let pairs = black_box([Padded { a: 1, b: 2 }, Padded { a: 3, b: 4 }]);
    print_usize(pairs.len());

    // Must fail closed with a registered abort rather than silently exposing JS objects.
    let bytes = unsafe { slice::from_raw_parts(pairs.as_ptr().cast::<u8>(), 16) };

    // Unreachable: `slice_from_parts` aborts above.
    print_i32(i32::from(bytes[0]));
}
