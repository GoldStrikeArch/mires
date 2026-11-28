//! Regression test for `GlobalAlloc::VTable` pointer constants (`const DynMetadata<dyn Trait>`)
//! and `ptr::from_raw_parts::<dyn Trait>` over both direct scalars and indirect structs.

#![no_std]
#![no_main]
#![feature(ptr_metadata)]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use core::ptr::{self, DynMetadata};

trait Compute {
    fn compute(&self) -> u32;
}

impl Compute for u32 {
    fn compute(&self) -> u32 {
        *self + 10
    }
}

struct Garlic(u32);

impl Compute for Garlic {
    fn compute(&self) -> u32 {
        self.0 * 21
    }
}

const U32_META: DynMetadata<dyn Compute> = ptr::metadata(&0u32 as &dyn Compute);
const GARLIC_META: DynMetadata<dyn Compute> = ptr::metadata(&Garlic(0) as &dyn Compute);

#[unsafe(no_mangle)]
pub fn rust_entry() {
    print_usize(U32_META.size_of());
    print_usize(U32_META.align_of());
    print_usize(GARLIC_META.size_of());
    print_usize(GARLIC_META.align_of());

    let n = 32u32;
    let p_n: *const dyn Compute = ptr::from_raw_parts(&raw const n as *const (), U32_META);
    print_u32(unsafe { (&*p_n).compute() });

    let g = Garlic(2);
    let p_g: *const dyn Compute = ptr::from_raw_parts(&raw const g as *const (), GARLIC_META);
    print_u32(unsafe { (&*p_g).compute() });

    let boxed = Box::new(Garlic(3));
    let raw = Box::into_raw(boxed);
    let p_box: *mut dyn Compute = ptr::from_raw_parts_mut(raw as *mut (), GARLIC_META);
    print_u32(unsafe { (&*p_box).compute() });
    drop(unsafe { Box::from_raw(raw) });

    print_bool(U32_META == ptr::metadata(&n as &dyn Compute));
    print_bool(GARLIC_META == ptr::metadata(&g as &dyn Compute));
}
