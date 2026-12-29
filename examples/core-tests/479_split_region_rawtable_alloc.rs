//! Regression test for `hashbrown` / `hashlink` / `yaml-rust2` split-region
//! `RawTable` heap allocations (`[Pad, T_{n-1}, ..., T_0 | CT_0, ..., CT_m]`):
//! trailing 1-byte control tags written before casting `ctrl` to `*mut T`,
//! backwards bucket writes, `resize_inner` byte `copy_nonoverlapping`,
//! `rehash_in_place` byte `swap_nonoverlapping`, `ptr::eq`, `offset_from`, and
//! `dealloc(ctrl.sub(ctrl_offset))`.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::alloc::{alloc, dealloc, Layout};
use alloc::string::String;
use core::mem::{size_of, MaybeUninit};
use core::ptr;

struct Entry {
    key: String,
    val: u32,
}

struct MiniRawTable {
    ctrl: *mut u8,
    ctrl_offset: usize,
    buckets: usize,
    layout: Layout,
}

impl MiniRawTable {
    unsafe fn new(buckets: usize) -> Self {
        let entry_size = size_of::<Entry>();
        let group_width = 8usize;
        // Include a 4-byte leading pad to test non-zero `pad` as well as `pad == 0`.
        let ctrl_offset = ((buckets * entry_size + 4) + (group_width - 1)) & !(group_width - 1);
        let total = ctrl_offset + buckets + group_width;
        let layout = Layout::from_size_align(total, 16).unwrap();
        let base = unsafe { alloc(layout) };
        let ctrl = unsafe { base.add(ctrl_offset) };
        unsafe { ptr::write_bytes(ctrl, 0xff, buckets + group_width) };
        Self {
            ctrl,
            ctrl_offset,
            buckets,
            layout,
        }
    }

    fn data_end(&self) -> *mut Entry {
        self.ctrl.cast::<Entry>()
    }

    unsafe fn bucket(&self, idx: usize) -> *mut Entry {
        unsafe { self.data_end().sub(idx + 1) }
    }

    unsafe fn bucket_ptr(&self, idx: usize) -> *mut u8 {
        unsafe { self.ctrl.sub((idx + 1) * size_of::<Entry>()) }
    }

    unsafe fn free_memory(self) {
        unsafe { dealloc(self.ctrl.sub(self.ctrl_offset), self.layout) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    unsafe {
        let t1 = MiniRawTable::new(4);
        print_bool(ptr::eq(t1.data_end().cast::<u8>(), t1.ctrl));
        print_u32(*t1.ctrl.add(0) as u32);
        print_u32(*t1.ctrl.add(3) as u32);

        // Write non-scalar `Entry` structs into buckets 0, 1, 2.
        t1.bucket(0).write(Entry {
            key: String::from("zero"),
            val: 10,
        });
        t1.bucket(1).write(Entry {
            key: String::from("one"),
            val: 20,
        });
        t1.bucket(2).write(Entry {
            key: String::from("two"),
            val: 30,
        });
        *t1.ctrl.add(0) = 0x11;
        *t1.ctrl.add(1) = 0x22;
        *t1.ctrl.add(2) = 0x33;

        // `Bucket::to_base_index` via `offset_from`.
        let idx1 = t1.data_end().offset_from(t1.bucket(1)) - 1;
        print_i32(idx1 as i32);

        // `rehash_in_place` byte-level `swap_nonoverlapping::<u8>` between bucket 0 and bucket 2.
        ptr::swap_nonoverlapping(t1.bucket_ptr(0), t1.bucket_ptr(2), size_of::<Entry>());
        print_str(&(*t1.bucket(0)).key);
        print_str(&(*t1.bucket(2)).key);
        print_u32((*t1.bucket(0)).val + (*t1.bucket(2)).val);

        // Wider aligned raw swaps (`MaybeUninit<u16>` and `MaybeUninit<u32>`) spanning whole
        // entries must preserve whole-entry movement just like `u8`.
        ptr::swap_nonoverlapping(
            t1.bucket_ptr(0).cast::<MaybeUninit<u16>>(),
            t1.bucket_ptr(2).cast::<MaybeUninit<u16>>(),
            size_of::<Entry>() / size_of::<u16>(),
        );
        print_str(&(*t1.bucket(0)).key);
        print_str(&(*t1.bucket(2)).key);
        print_u32((*t1.bucket(0)).val + (*t1.bucket(2)).val);

        ptr::swap_nonoverlapping(
            t1.bucket_ptr(0).cast::<MaybeUninit<u32>>(),
            t1.bucket_ptr(2).cast::<MaybeUninit<u32>>(),
            size_of::<Entry>() / size_of::<u32>(),
        );
        print_str(&(*t1.bucket(0)).key);
        print_str(&(*t1.bucket(2)).key);
        print_u32((*t1.bucket(0)).val + (*t1.bucket(2)).val);

        // `resize_inner` byte-level `copy_nonoverlapping::<u8>` into a larger table.
        let t2 = MiniRawTable::new(8);
        for i in 0..3 {
            ptr::copy_nonoverlapping(t1.bucket_ptr(i), t2.bucket_ptr(i + 4), size_of::<Entry>());
            *t2.ctrl.add(i + 4) = *t1.ctrl.add(i);
        }
        t1.free_memory();

        // Read moved entries from `t2`, verify control bytes untouched, drop entries, free `t2`.
        let e4 = t2.bucket(4).read();
        let e5 = t2.bucket(5).read();
        let e6 = t2.bucket(6).read();
        print_str(&e4.key);
        print_str(&e5.key);
        print_str(&e6.key);
        print_u32(e4.val + e5.val + e6.val);
        print_u32(*t2.ctrl.add(4) as u32 + *t2.ctrl.add(5) as u32 + *t2.ctrl.add(6) as u32);
        drop(e4);
        drop(e5);
        drop(e6);
        t2.free_memory();
    }
}
