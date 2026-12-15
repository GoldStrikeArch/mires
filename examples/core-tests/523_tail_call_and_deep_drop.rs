//! Verifies SSA self-tail-call elimination and iterative recursive `Box<T>` drop-glue lowering
//! past JavaScript call-stack ceilings in both `dev` and `release` profiles.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use core::hint::black_box;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

#[inline(never)]
fn depth(n: u32, acc: u32) -> u32 {
    if n == 0 {
        acc
    } else {
        depth(n - 1, acc + 1)
    }
}

#[inline(never)]
fn countdown_branches(n: u32, acc: u32) -> u32 {
    if n == 0 {
        acc
    } else if (n & 1) == 0 {
        countdown_branches(n - 1, acc.wrapping_add(2))
    } else {
        countdown_branches(n - 1, acc.wrapping_add(1))
    }
}

static NODE_DROPS: AtomicU32 = AtomicU32::new(0);
static EXPECTED_NODE: AtomicU32 = AtomicU32::new(0);
static ORDER_OK: AtomicBool = AtomicBool::new(true);

struct Node {
    val: u32,
    next: Option<Box<Node>>,
}

impl Drop for Node {
    fn drop(&mut self) {
        let expected = EXPECTED_NODE.load(Ordering::Relaxed);
        if self.val != expected {
            ORDER_OK.store(false, Ordering::Relaxed);
        }
        EXPECTED_NODE.store(expected.wrapping_sub(1), Ordering::Relaxed);
        NODE_DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

static LIST_DROPS: AtomicU32 = AtomicU32::new(0);

struct DropTick(u32);

impl Drop for DropTick {
    fn drop(&mut self) {
        let _ = black_box(self.0);
        LIST_DROPS.fetch_add(1, Ordering::Relaxed);
    }
}

enum List {
    Nil,
    Cons(DropTick, Box<List>),
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    print_u32(depth(black_box(50_000), black_box(0)));
    print_u32(countdown_branches(black_box(20_000), black_box(0)));

    let mut head: Option<Box<Node>> = None;
    let mut i = 0u32;
    while i < 20_000 {
        head = Some(Box::new(Node { val: i, next: head }));
        i += 1;
    }
    EXPECTED_NODE.store(19_999, Ordering::Relaxed);
    ORDER_OK.store(true, Ordering::Relaxed);
    NODE_DROPS.store(0, Ordering::Relaxed);
    drop(black_box(head));
    print_u32(NODE_DROPS.load(Ordering::Relaxed));
    print_bool(ORDER_OK.load(Ordering::Relaxed));

    let mut list = Box::new(List::Nil);
    let mut j = 0u32;
    while j < 20_000 {
        list = Box::new(List::Cons(DropTick(j), list));
        j += 1;
    }
    LIST_DROPS.store(0, Ordering::Relaxed);
    drop(black_box(list));
    print_u32(LIST_DROPS.load(Ordering::Relaxed));
}
