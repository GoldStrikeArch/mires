//! Both strings come from `String::new`, but the second exposes its backing vector
//! through `as_mut_vec`. Optimizing the first builder must preserve that projection.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::string::String;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // Region one: a mutable builder the planner commits — construction, growth, borrow, length
    // and capacity all stay observable.
    let mut a = String::new();
    a.push_str("alpha");
    a.push('!');
    print_str(&a);
    print_usize(a.len());
    print_bool(a.capacity() >= 6);

    // Region two: `as_mut_vec` projects inside the `String`'s own structure, which pins this
    // string in place. Its producer is the same `String::new` region one committed, so the
    // pinned value arrives through the registry's native-to-baseline adapter — an edge cut,
    // never a region kill.
    let mut b = String::new();
    let inner = unsafe { b.as_mut_vec() };
    print_usize(inner.len());
}
