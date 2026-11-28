//! Regression test for 1-byte indirect structs (`Dummy { _data: u8 }`, `Flag(bool)`, `Counted(u8)`)
//! in `Box`, `Box<[T]>`, `Box::clone_from`, `Vec`, `VecDeque`, and byte-buffer `pod_view` casts.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, PartialEq)]
struct Dummy {
    data: u8,
}

static DROPS: AtomicUsize = AtomicUsize::new(0);

struct Counted(u8);

impl Drop for Counted {
    fn drop(&mut self) {
        DROPS.fetch_add(self.0 as usize, Ordering::SeqCst);
    }
}

struct Flag(bool);

impl Drop for Flag {
    fn drop(&mut self) {
        if self.0 {
            DROPS.fetch_add(100, Ordering::SeqCst);
        }
    }
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // 1. Box<[Dummy]>::clone_from in-place mutation + pointer stability
    let control = vec![Dummy { data: 42 }; 8].into_boxed_slice();
    let mut copy = vec![Dummy { data: 84 }; 8].into_boxed_slice();
    let ptr_before = copy.as_ptr();
    copy.clone_from(&control);
    print_bool(copy == control);
    print_bool(core::ptr::eq(ptr_before, copy.as_ptr()));
    drop(copy);
    drop(control);

    // 2. Vec<Counted> + Box<[Counted]> drop & dealloc
    {
        let v: Vec<Counted> = (1u8..=5).map(Counted).collect();
        let b = v.into_boxed_slice();
        print_usize(b.len());
    }
    print_usize(DROPS.load(Ordering::SeqCst));

    // 3. VecDeque<Flag> retain + truncate + drop & dealloc
    {
        let mut dq = VecDeque::new();
        dq.push_back(Flag(true));
        dq.push_back(Flag(false));
        dq.push_front(Flag(true));
        dq.retain(|f| f.0);
        print_usize(dq.len());
    }
    print_usize(DROPS.load(Ordering::SeqCst));

    // 4. Existing byte buffers cast to `*const Dummy` still read via `pod_view`
    let arr = [11u8, 22, 33, 44];
    let p = arr.as_ptr() as *const Dummy;
    print_u32(unsafe { (*p.add(2)).data as u32 });

    let byte_vec = vec![55u8, 66, 77];
    let pv = byte_vec.as_ptr() as *const Dummy;
    print_u32(unsafe { (*pv.add(1)).data as u32 });
}
