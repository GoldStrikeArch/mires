//! Regression test for Phase 5 Wave 2 Root 1: selective fat-slice `&str` pointer/offset
//! provenance (plus recursive uninhabited-struct enum discriminant lowering).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::collections::BTreeMap;
use alloc::string::String;
use core::hint::black_box;
use core::marker::PhantomData;
use core::ptr;

static WORDS: [&str; 2] = ["hello world", "rust->js"];

enum Void {}

struct Impossible<T> {
    _void: Void,
    _marker: PhantomData<T>,
}

#[inline(never)]
fn always_err_impossible() -> Result<Impossible<i32>, i32> {
    Err(42)
}

#[inline(never)]
fn str_offset(base: &str, sub: &str) -> isize {
    (sub.as_ptr() as isize) - (base.as_ptr() as isize)
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    // 1. Identical-content subslices of `"a + a"` preserve distinct addresses and offsets.
    let base = black_box("a + a");
    let first = black_box(&base[0..1]);
    let second = black_box(&base[4..5]);
    let end = black_box(&base[5..5]);
    print_bool(first == second);
    print_bool(ptr::eq(first.as_ptr(), second.as_ptr()));
    print_bool(ptr::eq(first, second));
    print_i32(str_offset(base, first) as i32);
    print_i32(str_offset(base, second) as i32);
    print_i32(unsafe { second.as_ptr().offset_from(base.as_ptr()) } as i32);
    print_i32(unsafe { end.as_ptr().offset_from(base.as_ptr()) } as i32);

    // 2. Multi-byte UTF-8 subslices and host boundary printing (`fstr_out`).
    let utf8 = black_box("café 🦀 café");
    let u1 = black_box(&utf8[0..5]);
    let u2 = black_box(&utf8[11..16]);
    print_bool(u1 == u2);
    print_bool(ptr::eq(u1, u2));
    print_i32(str_offset(utf8, u2) as i32);
    print_str(utf8);
    print_str(u2);

    // 3. `String::as_ptr() == s.as_str().as_ptr()` and heap subslice offsets (`option::test_get_str`).
    let mut owned = black_box(String::from("prefix:suffix"));
    let owned_ptr = owned.as_ptr();
    let owned_ref: &str = black_box(owned.as_str());
    print_bool(ptr::eq(owned_ptr, owned_ref.as_ptr()));
    let suffix = black_box(&owned_ref[7..]);
    print_i32(unsafe { suffix.as_ptr().offset_from(owned_ptr) } as i32);
    owned.push_str("!");
    print_str(owned.as_str());

    // 4. `&mut str` -> `&str` reborrow preserves backing buffer address (`char::test_encode_utf8`).
    let mut buf = black_box([0u8; 4]);
    let buf_ptr = buf.as_ptr();
    let encoded_mut: &mut str = '🦀'.encode_utf8(&mut buf);
    let encoded_ref: &str = black_box(&*encoded_mut);
    print_bool(ptr::eq(encoded_ref.as_ptr(), buf_ptr));
    print_str(encoded_ref);

    // 5. `static` `&str` array provenance and subslice offsets.
    let w0 = black_box(WORDS[0]);
    let w0_sub = black_box(&w0[6..11]);
    print_bool(ptr::eq(w0, WORDS[0]));
    print_i32(str_offset(w0, w0_sub) as i32);
    print_str(w0_sub);

    // 6. Semantic ops under `fat_str`: `f64::from_str`, `BTreeMap<String, _>` lookup by `&str`,
    //    and `BTreeMap<&str, _>` preserving inserted `&str` key pointer provenance.
    let parsed: f64 = black_box(&"val=3.25"[4..]).parse().unwrap();
    print_f64(parsed);

    let mut owned_map: BTreeMap<String, i32> = BTreeMap::new();
    owned_map.insert(String::from("a"), 10);
    owned_map.insert(String::from("world"), 20);
    print_i32(*owned_map.get(second).unwrap());
    print_i32(*owned_map.get(w0_sub).unwrap());

    let mut ref_map: BTreeMap<&str, i32> = BTreeMap::new();
    ref_map.insert(second, 77);
    let (&stored_key, &stored_val) = ref_map.get_key_value(first).unwrap();
    print_i32(stored_val);
    print_i32(str_offset(base, stored_key) as i32);

    // 7. Uninhabited struct in `Result<Impossible<i32>, i32>` discriminant lowering.
    match black_box(always_err_impossible()) {
        Ok(_) => print_i32(-1),
        Err(v) => print_i32(v),
    }
}
