//! The initial string has three characters occupying six UTF-8 bytes.
//! Checking both length and capacity catches a counter based on host code units.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::string::String;
use core::fmt::Write;

fn shout(text: &str) -> usize {
    text.len()
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // Construction, byte-exact length and capacity.
    let mut text = String::new();
    print_usize(text.len());
    print_bool(text.capacity() == 0);
    text.push('a');
    text.push('é'); // Two UTF-8 bytes.
    text.push('☃'); // Three UTF-8 bytes.
    print_str(&text);
    print_usize(text.len());
    print_bool(text.capacity() >= 6);

    // An explicit capacity is preserved until growth demands more.
    let mut sized = String::with_capacity(16);
    print_usize(sized.len());
    print_usize(sized.capacity());
    sized.push_str("hello");
    print_usize(sized.capacity());
    sized.push_str(", world!");
    print_str(&sized);
    print_usize(sized.len());

    // `clear` empties the text and keeps the block.
    sized.clear();
    print_usize(sized.len());
    print_bool(sized.capacity() >= 16);

    // `as_str` and a borrow into an ordinary `&str` function.
    sized.push_str("carrier");
    print_usize(shout(sized.as_str()));

    // The `fmt::Write` sinks: `write_str` and `write_char` through the trait.
    let mut sink = String::new();
    sink.write_str("w=").unwrap();
    sink.write_char('9').unwrap();
    sink.write_char('°').unwrap();
    print_str(&sink);
    print_usize(sink.len());

    // Drop order: both builders die here; nothing observable remains.
}
