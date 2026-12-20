//! Hoisting an ES2018 constant must leave 32-bit paths usable on a host
//! without `BigInt`. A guarded read must still throw at the first use of
//! the constant, even if the host has installed a replacement constructor
//! since module initialization.

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::cell::Cell;

#[inline(never)]
fn narrow(x: u32) -> u32 {
    x.rotate_left(5) ^ (x >> 3)
}

/// A 64-bit constant on a branch the 32-bit path never takes.
#[inline(never)]
fn maybe_wide(x: u32, wide: bool) -> u32 {
    if wide {
        ((x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32
    } else {
        x ^ 0x5A5A_5A5A
    }
}

struct Which(Cell<u32>);
// SAFETY: the program is single threaded.
unsafe impl Sync for Which {}
/// Interior mutable, so the optimizer cannot fold what `pick` is asked for.
static WHICH: Which = Which(Cell::new(1));

/// Two constants whose only use is to be returned (`u128` keeps `IntRepr::BigInt` even when
/// 64-bit `u64` lowers to `(lo, hi)` pairs): without `BigInt` an unguarded read would hand
/// back the same placeholder for both, and `pick(w) == pick(w ^ 1)` would be `true`.
#[inline(never)]
fn pick(which: u32) -> u128 {
    if which == 0 {
        0x1111_2222_3333_4444_5555_6666_7777_8888
    } else {
        0x5555_6666_7777_8888_9999_aaaa_bbbb_cccc
    }
}

/// The program's other 64-bit constants, in an exported function.
#[unsafe(no_mangle)]
#[inline(never)]
pub fn hash64(x: u32) -> u32 {
    let wide = (x as u64 ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (wide >> 40) as u32
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    print_i32(narrow(0xDEAD_BEEF) as i32);
    print_u32(maybe_wide(7, false));
    print_str("next: the first 64-bit constant");
    let which = WHICH.0.get();
    print_bool(pick(which) == pick(which ^ 1));
    print_u32(maybe_wide(7, true));
    print_u32(hash64(3));
}
