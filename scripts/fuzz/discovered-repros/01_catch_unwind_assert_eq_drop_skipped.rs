//! Discovered by `scripts/fuzz/run.sh --std-ast` (and shrunk by `scripts/fuzz/shrink.mjs`)
//! against pre-Wave-1B/1C binaries (base commit `293e088842570e96409a1833ce8f20390574ca7f`).
//!
//! Bug: `assert_eq!` panicking inside `std::panic::catch_unwind` is caught (`is_err() == true`),
//! but live `Drop` guards inside the closure are NOT dropped (`drops=0` in `mires` across `dev`,
//! `release-size`, and `release-speed`, whereas native `rustc` drops `_g1` and prints `d:114` /
//! `drops=1`). By contrast, `Option::None.unwrap()`, OOB slice indexing, and div-by-zero inside
//! `catch_unwind` properly run `Drop::drop`.

use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicI32, Ordering};

static DROP_COUNT: AtomicI32 = AtomicI32::new(0);

struct DropGuard {
    tag: i32,
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        DROP_COUNT.fetch_add(1, Ordering::Relaxed);
        println!("d:{}", self.tag);
    }
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let d0 = DROP_COUNT.load(Ordering::Relaxed);
    let r = catch_unwind(AssertUnwindSafe(|| {
        let _g1 = DropGuard { tag: 114 };
        let lhs = black_box(33i32);
        let rhs = black_box(86i32);
        assert_eq!(lhs, rhs);
        0i32
    }));
    let d1 = DROP_COUNT.load(Ordering::Relaxed);
    println!("cu_assert={} drops={}", r.is_err(), d1 - d0);
}

#[cfg(not(mires))]
fn main() {
    rust_entry();
}
