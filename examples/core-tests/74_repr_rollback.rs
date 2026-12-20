//! Rebuilding a string from its text alone can lose reserved capacity.
//! The fixture checks length and capacity independently.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::string::String;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let mut s = String::with_capacity(4);
    s.push_str("ok");
    print_str(&s);
    print_usize(s.len());
    print_usize(s.capacity());
}
