//! Fat pointer <-> 2-word `#[repr(C)]` struct/tuple transmute (`alloctests::vec` `vec.rs:2020-2024`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::vec;
use core::hint::black_box;
use core::mem::transmute;
use core::ptr;

trait Eval {
    fn eval(&self) -> u32;
}

struct Answer(u32);

impl Eval for Answer {
    fn eval(&self) -> u32 {
        self.0
    }
}

#[repr(C)]
struct DynRepr {
    data: *mut (),
    vtable: *mut (),
}

fn ptr_metadata(p: *mut dyn Eval) -> *mut () {
    unsafe { transmute::<*mut dyn Eval, DynRepr>(p).vtable }
}

fn ptr_from_raw_parts(data: *mut (), vtable: *mut ()) -> *mut dyn Eval {
    unsafe { transmute::<DynRepr, *mut dyn Eval>(DynRepr { data, vtable }) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    let ans = Answer(42);
    let dyn_ref: &dyn Eval = &ans;
    let raw_dyn: *mut dyn Eval = ptr::from_ref(dyn_ref) as *mut dyn Eval;
    let vtable = ptr_metadata(black_box(raw_dyn));

    // Null data pointer with valid vtable stored in a repeating vec (alloctests::vec pattern).
    let null_dyn = ptr_from_raw_parts(ptr::null_mut(), vtable);
    let v = vec![null_dyn; 2];
    print_u32(u32::from(ptr::eq(v[0], null_dyn)));
    print_u32(u32::from(ptr::eq(ptr_metadata(v[1]), vtable)));

    // Reconstruct live trait object pointer and invoke through it.
    let repr = unsafe { transmute::<*mut dyn Eval, DynRepr>(black_box(raw_dyn)) };
    let rebuilt = ptr_from_raw_parts(repr.data, repr.vtable);
    print_u32(unsafe { (*rebuilt).eval() });

    // Slice fat pointer <-> (*const u32, usize) tuple transmute.
    let nums = black_box([10u32, 20, 30]);
    let sptr: *const [u32] = &nums[..];
    let (data, len): (*const u32, usize) = unsafe { transmute(sptr) };
    print_usize(len);
    let rebuilt_slice: *const [u32] = unsafe { transmute((data, len)) };
    print_u32(unsafe { (*rebuilt_slice)[2] });
}
