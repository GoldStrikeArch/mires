//! Discovered by `scripts/fuzz/run.sh --std-ast` against pre-Wave-1B/1C binaries
//! (base commit `293e088842570e96409a1833ce8f20390574ca7f`).
//!
//! Bug: `(-0.5f64).round_ties_even()` returns `+0.0` (`0x0000_0000_0000_0000`) instead of
//! IEEE-754 `-0.0` (`0x8000_0000_0000_0000`), and `(-0.5f32).round_ties_even()` returns `+0.0`
//! (`0x0000_0000`) instead of `-0.0` (`0x8000_0000`) across `dev`, `release-size`, and
//! `release-speed`.

use std::hint::black_box;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let r64 = black_box(-0.5f64).round_ties_even();
    let r32 = black_box(-0.5f32).round_ties_even();
    println!("f64_bits={:#018x}", r64.to_bits());
    println!("f32_bits={:#010x}", r32.to_bits());
}

#[cfg(not(mires))]
fn main() {
    rust_entry();
}
