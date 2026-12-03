//! Regression for `patches/0014-same-type-in-place-collect.patch`:
//! `in_place_collect` must use exact nominal type identity (`core::intrinsics::type_id`)
//! rather than `type_name` string equality so distinct local types that share a `type_name`
//! never unsoundly reuse each other's backing JS buffer, while true same-type pipelines
//! (including non-`'static` references) still collect in place.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;

#[inline(never)]
fn convert_colliding_u32_to_f32(vals: Vec<u32>) -> (bool, f32, f32, f32) {
    fn map_and_check<A, B, F: FnMut(A) -> B>(src: Vec<A>, f: F) -> (bool, Vec<B>) {
        let same_name = core::any::type_name::<A>() == core::any::type_name::<B>();
        let dst: Vec<B> = src.into_iter().map(f).collect();
        (same_name, dst)
    }

    let src = {
        struct S(u32);
        let v: Vec<S> = vals.into_iter().map(S).collect();
        v
    };
    let (same_name, out) = {
        struct S(f32);
        let (same_name, dst) = map_and_check(src, |x| S(x.0 as f32 + 0.5));
        (same_name, (dst[0].0, dst[1].0, dst[2].0))
    };
    (same_name, out.0, out.1, out.2)
}

#[inline(never)]
fn convert_colliding_u32_to_bytes(vals: Vec<u32>) -> (bool, u8, u8, u8, u8) {
    fn map_and_check<A, B, F: FnMut(A) -> B>(src: Vec<A>, f: F) -> (bool, Vec<B>) {
        let same_name = core::any::type_name::<A>() == core::any::type_name::<B>();
        let dst: Vec<B> = src.into_iter().map(f).collect();
        (same_name, dst)
    }

    let src = {
        struct S(u32);
        let v: Vec<S> = vals.into_iter().map(S).collect();
        v
    };
    let (same_name, bytes) = {
        struct S([u8; 4]);
        let (same_name, dst) = map_and_check(src, |x| S(x.0.to_le_bytes()));
        (same_name, dst[1].0)
    };
    (same_name, bytes[0], bytes[1], bytes[2], bytes[3])
}

#[inline(never)]
fn filter_refs_in_place<'a>(items: Vec<&'a u32>) -> Vec<&'a u32> {
    items.into_iter().filter(|&&x| x % 2 == 0).collect()
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // 1. Two distinct local `struct S` in the same function (u32 vs f32): same type_name, must not reuse buffer.
    let (same_name_f, f0, f1, f2) = convert_colliding_u32_to_f32(black_box(vec![1, 2, 3]));
    print_bool(same_name_f);
    print_f64(f0 as f64);
    print_f64(f1 as f64);
    print_f64(f2 as f64);

    // 2. Two distinct local `struct S` in the same function (u32 vs [u8; 4]): incompatible JS buffers.
    let (same_name_b, b0, b1, b2, b3) =
        convert_colliding_u32_to_bytes(black_box(vec![0x11223344, 0x04030201]));
    print_bool(same_name_b);
    print_u32(b0 as u32);
    print_u32(b1 as u32);
    print_u32(b2 as u32);
    print_u32(b3 as u32);

    // 3. Same-type Vec<u32> filter still reuses allocation in place.
    let v = black_box(vec![1_u32, 2, 3, 4, 5, 6]);
    let before = v.as_ptr();
    let filtered: Vec<u32> = v.into_iter().filter(|&x| x % 2 == 0).collect();
    print_bool(filtered.as_ptr() == before);
    print_usize(filtered.len());
    print_u32(filtered[0] + filtered[1] + filtered[2]);

    // 4. Non-'static same-type Vec<&'a u32> filter still works and reuses allocation in place.
    let backing = [10_u32, 11, 12, 13, 14];
    let refs: Vec<&u32> = backing.iter().collect();
    let refs_before = refs.as_ptr();
    let even_refs = filter_refs_in_place(black_box(refs));
    print_bool(even_refs.as_ptr() == refs_before);
    print_usize(even_refs.len());
    print_u32(*even_refs[0] + *even_refs[1] + *even_refs[2]);
}
