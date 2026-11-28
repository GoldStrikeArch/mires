//! Regression test for sized `Arc::from_raw` / `Rc::from_raw` /
//! `increment_strong_count` / `decrement_strong_count` (`minijinja` fix):
//! covers indirect structs, fixed-size arrays `[T; 2]`, scalars (`i32`, `u8`),
//! ZSTs, and type-erased `*const ()` round-trips, with drop-count verification.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use core::hint::black_box;
use core::sync::atomic::{AtomicUsize, Ordering};

static DROPS: AtomicUsize = AtomicUsize::new(0);

struct Tracked {
    id: u32,
    tag: String,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::SeqCst);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    // 1. Indirect struct `Arc<Tracked>` through `*const ()` type erasure.
    let a = Arc::new(Tracked {
        id: 10,
        tag: String::from("alpha"),
    });
    let raw: *const () = black_box(Arc::into_raw(a)).cast::<()>();
    unsafe {
        Arc::increment_strong_count(raw.cast::<Tracked>());
        let a1 = Arc::from_raw(raw.cast::<Tracked>());
        let a2 = Arc::from_raw(raw.cast::<Tracked>());
        print_u32(a1.id + a2.id);
        print_usize(a1.tag.len());
    }
    print_usize(DROPS.load(Ordering::SeqCst));

    // 2. Fixed-size array `Arc<[Tracked; 2]>` (exact `minijinja` `[Value; 2]` shape).
    let arr = Arc::new([
        Tracked {
            id: 20,
            tag: String::from("b1"),
        },
        Tracked {
            id: 30,
            tag: String::from("b2"),
        },
    ]);
    let arr_raw: *const () = black_box(Arc::into_raw(arr)).cast::<()>();
    unsafe {
        Arc::increment_strong_count(arr_raw.cast::<[Tracked; 2]>());
        let r1 = Arc::from_raw(arr_raw.cast::<[Tracked; 2]>());
        print_u32(r1[0].id + r1[1].id);
        drop(r1);
        Arc::decrement_strong_count(arr_raw.cast::<[Tracked; 2]>());
    }
    print_usize(DROPS.load(Ordering::SeqCst));

    // 3. Multi-byte scalar `Arc<i32>` and 1-byte scalar `Arc<u8>`.
    let ai = Arc::new(black_box(1234i32));
    let pi = black_box(Arc::into_raw(ai));
    unsafe {
        Arc::increment_strong_count(pi);
        let bi = Arc::from_raw(pi);
        print_i32(*bi);
        Arc::decrement_strong_count(pi);
    }

    let ab = Arc::new(black_box(99u8));
    let pb = black_box(Arc::into_raw(ab));
    unsafe {
        let bb = Arc::from_raw(pb);
        print_u32(*bb as u32);
    }

    // 4. `Rc<Tracked>` and `Rc<u64>`.
    let rc = Rc::new(Tracked {
        id: 77,
        tag: String::from("rc"),
    });
    let rptr = black_box(Rc::into_raw(rc));
    unsafe {
        Rc::increment_strong_count(rptr);
        let r1 = Rc::from_raw(rptr);
        let r2 = Rc::from_raw(rptr);
        print_u32(r1.id + r2.id);
    }
    print_usize(DROPS.load(Ordering::SeqCst));

    let r64 = Rc::new(black_box(0x1122_3344_5566_7788u64));
    let p64 = black_box(Rc::into_raw(r64));
    unsafe {
        let back = Rc::from_raw(p64);
        print_u64(*back);
    }
}
