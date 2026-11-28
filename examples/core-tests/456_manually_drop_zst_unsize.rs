//! Regression test for unsizing `ManuallyDrop<[Zst; N]>` to `ManuallyDrop<[Zst]>` (lockstep
//! struct tails where the sized side contains only zero-sized fields).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use core::mem::ManuallyDrop;
use core::sync::atomic::{AtomicUsize, Ordering};

static DROPS: AtomicUsize = AtomicUsize::new(0);

struct ZstDrop;

impl Drop for ZstDrop {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::SeqCst);
    }
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let mut b: Box<ManuallyDrop<[ZstDrop]>> = Box::new(ManuallyDrop::new([ZstDrop, ZstDrop, ZstDrop]));
    print_usize(b.len());
    print_usize(DROPS.load(Ordering::SeqCst));
    unsafe {
        ManuallyDrop::drop(&mut *b);
    }
    print_usize(DROPS.load(Ordering::SeqCst));
    drop(b);
    print_usize(DROPS.load(Ordering::SeqCst));
}
