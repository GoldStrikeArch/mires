//! Homogeneous-byte POD struct byte views (`GenericArray`-like nested `#[repr(C)]` trees):
//! read/write aliasing byte views, `MaybeUninit` slot initialization, reverse `pod_unbyte_view`
//! with `ptr::write` subtree overwrite, slice-of-tree -> slice-of-byte-array, and ref transmute.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;
use core::marker::PhantomData;
use core::mem::{ManuallyDrop, MaybeUninit};
use core::ptr;
use core::slice;

#[repr(C)]
#[derive(Clone, Copy)]
struct Leaf {
    data: u8,
    _z: PhantomData<u8>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Node2 {
    left: Leaf,
    right: Leaf,
    _m: PhantomData<u8>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Node4 {
    left: Node2,
    right: Node2,
    _m: PhantomData<u8>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Node8 {
    left: Node4,
    right: Node4,
    _m: PhantomData<u8>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair4 {
    a: Node4,
    b: Node4,
}

#[inline(never)]
fn as_bytes_mut(t: &mut Node8) -> &mut [u8] {
    unsafe { slice::from_raw_parts_mut(ptr::from_mut(t).cast::<u8>(), 8) }
}

#[inline(never)]
fn as_bytes(t: &Node8) -> &[u8] {
    unsafe { slice::from_raw_parts(ptr::from_ref(t).cast::<u8>(), 8) }
}

#[inline(never)]
fn ref_to_array(t: &Node8) -> &[u8; 8] {
    let md = ManuallyDrop::new(t);
    unsafe { ptr::read(ptr::from_ref(&*md).cast::<&[u8; 8]>()) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_entry() {
    // 1. MaybeUninit<Node8> initialized through mutable byte view (ArrayBuilder pattern).
    let mut uninit = MaybeUninit::<Node8>::uninit();
    unsafe {
        let p = uninit.as_mut_ptr();
        let s = as_bytes_mut(&mut *p);
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i as u8 + 1) * 10;
        }
    }
    let mut tree = black_box(unsafe { uninit.assume_init() });
    let bytes = as_bytes(&tree);
    print_u32(u32::from(bytes[0]));
    print_u32(u32::from(bytes[7]));

    // 2. Reference-to-array transmute (`generic_array::transmute::<&Self, &[u8; 8]>`).
    let arr_ref = ref_to_array(&tree);
    print_u32(u32::from(arr_ref[3]));

    // 3. Slice cast `&[Node8] -> &[[u8; 8]]` (`sha1::compress` pattern).
    let one: &[Node8] = slice::from_ref(&tree);
    let as_arrs: &[[u8; 8]] =
        unsafe { &*(ptr::from_ref(one) as *const [[u8; 8]]) };
    print_u32(u32::from(as_arrs[0][5]));

    // 4. Reverse `pod_unbyte_view` + `ptr::write` subtree overwrite (`inout` / `chacha20` pattern).
    let mut raw = black_box([1u8, 2, 3, 4, 5, 6, 7, 8]);
    unsafe {
        let view_ptr = raw.as_mut_ptr().cast::<Node8>();
        let read_back = ptr::read(view_ptr);
        print_u32(u32::from(as_bytes(&read_back)[4]));
        as_bytes_mut(&mut tree)[0] = 99;
        as_bytes_mut(&mut tree)[7] = 77;
        ptr::write(view_ptr, tree);
    }
    print_u32(u32::from(raw[0]));
    print_u32(u32::from(raw[7]));

    // 5. Distinct homogeneous-byte aggregate cast (`*mut Node8 -> *mut Pair4`).
    unsafe {
        let pair_ptr = ptr::from_mut(&mut tree).cast::<Pair4>();
        (*pair_ptr).b.right.right.data = 123;
    }
    print_u32(u32::from(as_bytes(&tree)[7]));
}
