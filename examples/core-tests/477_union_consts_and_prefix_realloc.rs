//! Regression test for `aho-corasick` and `regex` fixes:
//! 1. Non-ZST `union` constants (all-uninit ZST active field like `memchr`'s
//!    `SearcherKind { empty: () }` and initialized scalar field under `-O`).
//! 2. `realloc` and `dealloc` on zero-offset aggregate prefix pointers.
//! 3. `pod_unproject_or` with numeric tuple field key `0` on `Vec<(u8, u32)>`.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, dealloc, realloc, Layout};
use alloc::vec::Vec;
use core::hint::black_box;

#[derive(Copy, Clone)]
union SearcherKind {
    empty: (),
    pair: (u32, u32),
}

struct Searcher {
    kind_tag: u8,
    kind: SearcherKind,
}

const EMPTY_SEARCHER: Searcher = Searcher {
    kind_tag: 0,
    kind: SearcherKind { empty: () },
};

const PAIR_SEARCHER: Searcher = Searcher {
    kind_tag: 1,
    kind: SearcherKind { pair: (17, 25) },
};

#[repr(C)]
struct Header {
    head: u32,
    tail: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    // 1. Non-ZST union constants (both all-uninit ZST field and initialized field).
    let s0 = black_box(EMPTY_SEARCHER);
    print_u32(s0.kind_tag as u32);
    let s1 = black_box(PAIR_SEARCHER);
    let (a, b) = unsafe { s1.kind.pair };
    print_u32(s1.kind_tag as u32 * 100 + a + b);

    // 2. `realloc` and `dealloc` through a zero-offset field prefix pointer.
    unsafe {
        let layout = Layout::array::<Header>(2).unwrap();
        let raw = alloc(layout).cast::<Header>();
        raw.write(Header { head: 11, tail: 22 });
        raw.add(1).write(Header { head: 33, tail: 44 });
        let prefix_u32: *mut u32 = raw.cast::<u32>();
        let prefix_u8: *mut u8 = prefix_u32.cast::<u8>();
        let new_layout = Layout::array::<Header>(4).unwrap();
        let grown = realloc(prefix_u8, layout, new_layout.size()).cast::<Header>();
        grown.add(2).write(Header { head: 55, tail: 66 });
        let sum = (*grown).head
            + (*grown).tail
            + (*grown.add(1)).head
            + (*grown.add(2)).tail;
        print_u32(sum);
        let dealloc_prefix: *mut u8 = grown.cast::<u32>().cast::<u8>();
        dealloc(dealloc_prefix, new_layout);
    }

    // 3. `Vec<(u8, u32)>` (numeric tuple field key `0` in `pod_unproject_or`).
    let mut pairs: Vec<(u8, u32)> = Vec::new();
    for i in 0..12u32 {
        pairs.push(((i & 0xff) as u8, i * 10));
    }
    let mut acc = 0u32;
    for &(tag, val) in &pairs {
        acc += tag as u32 + val;
    }
    print_u32(acc);
}
