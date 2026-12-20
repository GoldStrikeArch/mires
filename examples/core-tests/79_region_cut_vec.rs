//! Raw pointer operations inside the standard library need not constrain
//! a caller that observes only public collection operations. The vector
//! and string here must retain their length and contents after mutation.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::string::String;
use alloc::vec::Vec;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // The vec region: construction, growth, indexing, removal, capacity.
    let mut values: Vec<u32> = Vec::new();
    values.push(3);
    values.push(5);
    values.push(8);
    print_usize(values.len());
    print_u32(values[0]);
    print_u32(values.remove(1));
    print_u32(values[1]);
    print_bool(values.capacity() >= 2);

    // The string region: construction, growth, length, a shared read, clear.
    let mut text = String::new();
    text.push('r');
    text.push_str("ust");
    print_usize(text.len());
    print_str(&text);
    text.clear();
    print_usize(text.len());
}
