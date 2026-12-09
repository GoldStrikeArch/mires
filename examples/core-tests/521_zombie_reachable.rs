//! A zombie the program can reach is an error, reported where it was recorded.
//!
//! `rust_entry` calls `align_down` (`ptr_mask`) and `repack` (size-changing aggregate pointer
//! pun), so link-time reachability keeps both items and turns their zombies into diagnostics
//! naming this file plus the chain of items that made them reachable.

#![no_std]
#![no_main]
#![feature(core_intrinsics)]
#![allow(internal_features)]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

#[inline(never)]
fn align_down(p: *const i32) -> *const i32 {
    core::intrinsics::ptr_mask(p, 3)
}

pub struct Pair {
    pub a: i32,
    pub b: i32,
}

pub struct Triple {
    pub a: i32,
    pub b: i32,
    pub c: i32,
}

#[inline(never)]
fn repack(p: *const Pair) -> *const Triple {
    p as *const Triple
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let x = 7;
    let _ = align_down(&x as *const i32);
    let pair = Pair { a: 1, b: 2 };
    let _ = repack(&pair as *const Pair);
    print_i32(0);
}
