//! Regression test for `String::retain` on multi-byte UTF-8 strings under hybrid/UTF-16 string
//! representations (where the deleted gap in the backing buffer temporarily contains non-UTF-8
//! leftover bytes while the unread suffix remains valid UTF-8).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::string::String;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let mut s = String::from("α_β_γ");
    s.retain(|c| c != '_');
    print_str(&s);
    print_usize(s.len());

    let mut t = String::from("héllo_🦀_wörld");
    t.retain(|c| c != '_' && c != '🦀');
    print_str(&t);
    print_usize(t.len());

    let mut u = String::from("αβγδε");
    u.retain(|c| c == 'β' || c == 'δ');
    print_str(&u);
    print_usize(u.len());
}
