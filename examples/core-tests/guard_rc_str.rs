//! The boundary of `Rc::<str>::from_raw`: `Rc::<str>::from` and `Rc::<str>::from_raw` work over
//! live `RcInner<str>` allocations (see `433_str_tail_dst.rs`), while `Rc::<str>::from_raw` on a
//! bare static string literal aborts loudly at runtime because the pointer does not name a live
//! `RcInner<str>` block.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::rc::Rc;

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let raw: *const str = "statue";
    let shared: Rc<str> = unsafe { Rc::from_raw(raw) };
    print_usize(shared.len());
}
