//! Flattening a direct call can split a mutable argument into scalar fields.
//! `step` must write back both fields. `peek` only reads its argument, and
//! `keep` passes the whole argument to an export with a fixed calling convention.
//! Use `js-jir-flat-abi=off` to compare with the original calls.

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

#[derive(Clone, Copy)]
struct Pair {
    high: u32,
    low: u32,
}

#[inline(never)]
fn step(acc: &mut Pair, k: Pair) {
    acc.high = acc.high.wrapping_mul(5).wrapping_add(k.high);
    acc.low = (acc.low ^ k.low).wrapping_add(acc.high);
}

#[inline(never)]
fn peek(p: &Pair) -> u32 {
    p.high ^ p.low
}

/// Exported, so the link step may not change how it is called.
#[no_mangle]
pub fn spread(p: Pair) -> u32 {
    p.high.wrapping_mul(3).wrapping_add(p.low)
}

#[inline(never)]
fn keep(p: Pair) -> u32 {
    spread(p)
}

#[no_mangle]
pub fn flat_abi_spill(seed: u32) -> u32 {
    let mut acc = Pair {
        high: seed,
        low: seed ^ 0xffff,
    };
    let mut i = 0_u32;
    while i < 4 {
        step(
            &mut acc,
            Pair {
                high: i,
                low: i.wrapping_mul(7),
            },
        );
        i += 1;
    }
    peek(&acc).wrapping_add(keep(acc))
}

#[no_mangle]
pub fn rust_entry() {
    print_u32(flat_abi_spill(1));
    print_u32(flat_abi_spill(0xdead_beef));
}
