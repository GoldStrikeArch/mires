//! Regression test for:
//! 1. Generalized homogeneous-scalar POD layout views (`GenericArray<i32, U4>` / `U2` with `u64`
//!    <-> `[T; N]` / `&[T]` / `&mut [T]` + `MaybeUninit` element-by-element initialization);
//! 2. `#[repr(u8)]` fieldless numeric enum pointer casts to `[u8; N]` (`tinystr` & `utf_types`);
//! 3. Nested `MaybeUninit<MaybeUninit<[Rc<i32>; 1]>>::assume_init()` (`smallvec` `test_retain`).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::rc::Rc;
use core::mem::{ManuallyDrop, MaybeUninit};
use core::ptr;
use core::slice;

#[repr(C)]
#[derive(Copy, Clone)]
struct Pair<T> {
    a: T,
    b: T,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Quad<T> {
    lo: Pair<T>,
    hi: Pair<T>,
}

#[repr(u8)]
#[derive(Copy, Clone)]
#[allow(dead_code)]
enum AsciiByte {
    A = b'A',
    B = b'B',
    C = b'C',
    D = b'D',
}

#[repr(transparent)]
struct TinyStr4([AsciiByte; 4]);

#[repr(C)]
struct TwoByte {
    lead: AsciiByte,
    trail: AsciiByte,
}

unsafe fn generic_transmute<A, B>(a: A) -> B {
    let a = ManuallyDrop::new(a);
    unsafe { ptr::read(&*a as *const A as *const B) }
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // 1. `[i32; 4] <-> Quad<i32>` + slice deref/deref_mut + from_slice + MaybeUninit builder.
    let mut q: Quad<i32> = unsafe { generic_transmute([10i32, 20, 30, 40]) };
    let s: &[i32] = unsafe { slice::from_raw_parts(&q as *const Quad<i32> as *const i32, 4) };
    print_i32(s[0] + s[1] + s[2] + s[3]);
    let sm: &mut [i32] =
        unsafe { slice::from_raw_parts_mut(&mut q as *mut Quad<i32> as *mut i32, 4) };
    sm[2] = 300;
    let back: [i32; 4] = unsafe { generic_transmute(q) };
    print_i32(back[2]);

    // Reference transmute `&[i32; 4] <-> &Quad<i32>` and `from_slice`.
    let raw_arr = [1i32, 2, 3, 4];
    let q_ref: &Quad<i32> = unsafe { &*(raw_arr.as_ptr() as *const Quad<i32>) };
    let arr_ref: &[i32; 4] = unsafe { generic_transmute(q_ref) };
    print_i32(arr_ref[0] + arr_ref[3]);

    // `MaybeUninit<Quad<u64>>` lazy init via `&mut *uninit.as_mut_ptr()` (BigInt leaves).
    let mut uninit: MaybeUninit<Quad<u64>> = MaybeUninit::uninit();
    unsafe {
        let dst =
            slice::from_raw_parts_mut(&mut *uninit.as_mut_ptr() as *mut Quad<u64> as *mut u64, 4);
        dst[0] = 100;
        dst[1] = 200;
        dst[2] = 300;
        dst[3] = 400;
    }
    let init_q = unsafe { uninit.assume_init() };
    print_i64((init_q.lo.a + init_q.hi.b) as i64);

    // 2. `#[repr(u8)]` numeric enum arrays & structs -> `[u8; N]` (`tinystr` & `utf_types`).
    let ts = TinyStr4([AsciiByte::A, AsciiByte::B, AsciiByte::C, AsciiByte::D]);
    let ts_bytes: &[u8; 4] = unsafe { &*(&ts as *const TinyStr4 as *const [u8; 4]) };
    print_i32((ts_bytes[0] + ts_bytes[3]) as i32);

    let tb = TwoByte {
        lead: AsciiByte::B,
        trail: AsciiByte::C,
    };
    let tb_bytes: &[u8; 2] = unsafe { &*(&tb as *const TwoByte as *const [u8; 2]) };
    print_i32((tb_bytes[0] + tb_bytes[1]) as i32);

    // 3. Nested `MaybeUninit<MaybeUninit<[Rc<i32>; 1]>>::assume_init()` (`smallvec::test_retain`).
    let empty: MaybeUninit<[Rc<i32>; 1]> =
        unsafe { MaybeUninit::<MaybeUninit<[Rc<i32>; 1]>>::uninit().assume_init() };
    let mut slot = empty;
    slot.write([Rc::new(77)]);
    let arr = unsafe { slot.assume_init() };
    print_i32(*arr[0]);
}
