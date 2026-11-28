//! Cross-track regression test for:
//! 1. `[Cell<u32>; N]::each_ref()` / `each_mut()` (`[*const Cell<u32>; N] -> [&Cell<u32>; N]`)
//!    preserving pointer provenance rather than converting slots to bare integer addresses.
//! 2. `CastKind::PointerExposeProvenance` into 64-bit/128-bit integers (`ptr as u64`,
//!    `fn_ptr as u64`, `ptr as i64`, `ptr as u128`) wrapping `__rt.addr(...)` in `BigInt(...)`.
//! 3. Thin casts & `transmute::<*const Extern, usize>` involving `extern type`.
//! 4. `AtomicBool` stored as a struct field (`pod_view` over string-keyed field slots).

#![no_std]
#![no_main]
#![feature(extern_types)]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::cell::Cell;
use core::hint::black_box;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

unsafe extern "C" {
    type Extern;
}

struct Flags {
    dropped_twice: AtomicBool,
    alive: AtomicUsize,
}

fn sample_fn(x: i32) -> i32 {
    x + 1
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    let counts = [const { Cell::new(0u32) }; 4];
    for (i, c) in counts.each_ref().into_iter().enumerate() {
        c.set((i as u32 + 1) * 10);
    }
    let vals: [u32; 4] = counts.each_ref().map(Cell::get);
    for v in vals {
        print_u32(v);
    }

    let mut pairs = [(1u32, 2u32), (3, 4)];
    for p in pairs.each_mut() {
        p.0 += 10;
        p.1 += 20;
    }
    print_u32(pairs[0].0);
    print_u32(pairs[0].1);
    print_u32(pairs[1].0);
    print_u32(pairs[1].1);

    let x = black_box(42u32);
    let p: *const u32 = black_box(&x as *const u32);
    let a32 = p as usize;
    let a64 = p as u64;
    let ai64 = p as i64;
    let a128 = p as u128;
    print_u32(u32::from(a64 == a32 as u64 && a64 != 0));
    print_u32(u32::from(ai64 == a32 as i64));
    print_u32(u32::from(a128 == a32 as u128));

    let fp: fn(i32) -> i32 = black_box(sample_fn as fn(i32) -> i32);
    let fp64 = fp as u64;
    print_u32(u32::from(fp64 != 0));

    let ec: *const Extern = black_box(ptr::null());
    let em: *mut Extern = black_box(ptr::null_mut());
    let non_null_ec = black_box((&x as *const u32) as *const Extern);
    print_u32(u32::from(ec.is_null()));
    print_u32(u32::from(em.is_null()));
    print_u32(u32::from(non_null_ec.is_null()));
    print_u32(u32::from(ec.addr() == 0 && non_null_ec.addr() != 0));

    let flags = black_box(Flags {
        dropped_twice: AtomicBool::new(false),
        alive: AtomicUsize::new(3),
    });
    print_u32(u32::from(flags.dropped_twice.load(Ordering::SeqCst)));
    flags.dropped_twice.store(true, Ordering::SeqCst);
    print_u32(u32::from(flags.dropped_twice.load(Ordering::SeqCst)));
    flags.dropped_twice.store(false, Ordering::SeqCst);
    print_u32(u32::from(flags.dropped_twice.load(Ordering::SeqCst)));
    print_usize(flags.alive.fetch_sub(1, Ordering::SeqCst));
    print_usize(flags.alive.load(Ordering::SeqCst));
}
