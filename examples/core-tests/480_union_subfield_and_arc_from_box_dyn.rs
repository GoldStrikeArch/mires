//! Regression test for:
//! 1. Sub-field writes into an inactive indirect aggregate variant of a `union`
//!    (`hashlink::linked_hash_map::push_free`: `(*node).links.free.next = ...`).
//! 2. `Arc::from(Box<dyn Trait>)` and `Rc::from(Box<dyn Trait>)` (`handlebars`:
//!    uninitialized `tail_ref` + `copy_nonoverlapping` into `ArcInner<dyn T>::data`),
//!    for both non-ZST and ZST concrete implementors, with drop-count checks.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use core::hint::black_box;
use core::sync::atomic::{AtomicUsize, Ordering};

#[derive(Copy, Clone)]
struct ValueLinks {
    prev: usize,
    next: usize,
}

#[derive(Copy, Clone)]
struct FreeLink {
    next: Option<usize>,
}

union Links {
    value: ValueLinks,
    free: FreeLink,
}

struct Node {
    tag: u32,
    links: Links,
}

static DYN_DROPS: AtomicUsize = AtomicUsize::new(0);

trait Scorer {
    fn score(&self, x: u32) -> u32;
}

struct Weighted {
    label: String,
    weight: u32,
}

impl Scorer for Weighted {
    fn score(&self, x: u32) -> u32 {
        x * self.weight + self.label.len() as u32
    }
}

impl Drop for Weighted {
    fn drop(&mut self) {
        DYN_DROPS.fetch_add(1, Ordering::SeqCst);
    }
}

struct Identity;

impl Scorer for Identity {
    fn score(&self, x: u32) -> u32 {
        x + 1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    // 1. Sub-field write switching active variant of `union Links` (`value` -> `free.next`).
    let mut node = black_box(Node {
        tag: 7,
        links: Links {
            value: ValueLinks { prev: 1, next: 2 },
        },
    });
    unsafe {
        node.links.free.next = Some(99);
        print_u32(node.tag + node.links.free.next.unwrap() as u32);
        node.links.value.prev = 40;
        node.links.value.next = 50;
        print_usize(node.links.value.prev + node.links.value.next);
    }

    // 2. `Arc::from(Box<dyn Scorer>)` for non-ZST concrete struct (`Weighted`).
    {
        let boxed: Box<dyn Scorer> = Box::new(Weighted {
            label: String::from("abc"),
            weight: 10,
        });
        let arc: Arc<dyn Scorer> = Arc::from(black_box(boxed));
        let arc2 = Arc::clone(&arc);
        print_u32(arc.score(4) + arc2.score(5));
        drop(arc);
        print_usize(DYN_DROPS.load(Ordering::SeqCst));
        drop(arc2);
    }
    print_usize(DYN_DROPS.load(Ordering::SeqCst));

    // 3. `Arc::from(Box<dyn Scorer>)` for ZST concrete struct (`Identity`).
    {
        let boxed: Box<dyn Scorer> = Box::new(Identity);
        let arc: Arc<dyn Scorer> = Arc::from(black_box(boxed));
        print_u32(arc.score(41));
    }

    // 4. `Rc::from(Box<dyn Scorer>)` for non-ZST concrete struct.
    {
        let boxed: Box<dyn Scorer> = Box::new(Weighted {
            label: String::from("xy"),
            weight: 3,
        });
        let rc: Rc<dyn Scorer> = Rc::from(black_box(boxed));
        let rc2 = Rc::clone(&rc);
        print_u32(rc.score(6) + rc2.score(7));
    }
    print_usize(DYN_DROPS.load(Ordering::SeqCst));
}
