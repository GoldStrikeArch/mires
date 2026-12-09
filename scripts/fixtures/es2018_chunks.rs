#![no_std]
#![no_main]

#[path = "../../examples/core-tests/prelude.rs"]
mod prelude;
use prelude::*;

/// Reached from both islands, so it belongs to neither.
fn shared_add(x: i32) -> i32 {
    x + x
}

/// Reached from island A only.
fn only_a(x: i32) -> i32 {
    shared_add(x) + 1
}

/// Reached from island B only.
fn only_b(x: i32) -> i32 {
    shared_add(x) - 1
}

#[unsafe(no_mangle)]
pub fn __island_a() {
    print_str("a");
    print_i32(only_a(20));
}

#[unsafe(no_mangle)]
pub fn __island_b() {
    print_str("b");
    print_i32(only_b(20));
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    __island_a();
    __island_b();
}
