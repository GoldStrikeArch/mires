//! A zombie the program can reach is an error, reported where it was recorded.
//!
//! `rust_entry` calls `gpu_devices` (`offload_get_num_devices`) and `repack` (size-changing
//! aggregate pointer pun), so link-time reachability keeps both items and turns their zombies into
//! diagnostics naming this file plus the chain of items that made them reachable.

#![no_std]
#![no_main]
#![feature(core_intrinsics)]
#![allow(internal_features)]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

#[inline(never)]
fn gpu_devices() -> i32 {
    core::intrinsics::offload_get_num_devices()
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
    let _ = gpu_devices();
    let pair = Pair { a: 1, b: 2 };
    let _ = repack(&pair as *const Pair);
    print_i32(0);
}
