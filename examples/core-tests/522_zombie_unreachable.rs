//! Unreachable zombies cost nothing and are eliminated from the emitted program.
//!
//! Neither `align_down` nor `repack` carries `#[no_mangle]` / `#[export_name]` / `#[used]` or
//! is called from `rust_entry`, so reachability drops them along with every unreachable zombie in
//! `core` (`522_zombie_unreachable.absent` checks that neither survives into the JS output).

#![no_std]
#![no_main]
#![feature(core_intrinsics)]
#![allow(internal_features, dead_code)]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

#[inline(never)]
pub fn align_down(p: *const i32) -> *const i32 {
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
pub fn repack(p: *const Pair) -> *const Triple {
    p as *const Triple
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    print_i32(7);
}
