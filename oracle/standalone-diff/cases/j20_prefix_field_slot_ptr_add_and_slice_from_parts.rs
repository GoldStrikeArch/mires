// Regression C1: `$pr` prefix pointer casts (`&pair as *const Pair as *const u32`), escaping
// scalar field `RawView` (`addr_of!(pair.a)`), and scaled/field-slot/prefix pointers flowing
// through `#[inline(never)]` callees, struct fields, and `if/else` joins into `ptr::add` /
// `wrapping_add` and `slice::from_raw_parts`.

use std::hint::black_box;
use std::ptr;
use std::slice;

#[repr(C)]
struct Pair {
    a: u32,
    b: u32,
}

#[repr(C)]
struct TaggedHead {
    head: u32,
    label: &'static str,
}

struct PtrHolder {
    p: *const u32,
}

struct BytePtrHolder {
    p: *const u8,
}

#[inline(never)]
unsafe fn read_pair_prefix(p: *const u32, zero: usize, one: usize) -> (u32, u32, u32, u32, u32) {
    let p0 = p.add(zero);
    let p1 = p.add(one);
    let w1 = p.wrapping_add(one);
    let s = slice::from_raw_parts(p0, 2);
    (*p0, *p1, *w1, s[0], s[1])
}

#[inline(never)]
unsafe fn read_tagged_prefix(p: *const u32, zero: usize) -> (u32, u32, &'static str, &'static str) {
    let p0 = p.add(zero);
    let s = slice::from_raw_parts(p0, 1);
    let back_p0 = &*(p0 as *const TaggedHead);
    let back_slice = &*(s.as_ptr() as *const TaggedHead);
    (*p0, s[0], back_p0.label, back_slice.label)
}

#[inline(never)]
unsafe fn read_scalar_field_slot(p: *const u32, zero: usize, one: usize) -> (u32, u32, u32, u32) {
    let p0 = p.add(zero);
    let back = p.add(one).sub(one);
    let wrap_back = p.wrapping_add(one).wrapping_sub(one);
    let s = slice::from_raw_parts(p, 1);
    (*p0, *back, *wrap_back, s[0])
}

#[inline(never)]
unsafe fn read_holder_two(h: PtrHolder, idx: usize) -> (u32, u32, u32) {
    let stepped = h.p.add(idx);
    let s = slice::from_raw_parts(h.p, 2);
    (*stepped, s[0], s[1])
}

#[inline(never)]
unsafe fn read_holder_one(h: PtrHolder, zero: usize) -> (u32, u32) {
    let stepped = h.p.add(zero);
    let s = slice::from_raw_parts(stepped, 1);
    (*stepped, s[0])
}

#[inline(never)]
unsafe fn read_byte_holder(h: BytePtrHolder, off: usize) -> (u8, u8, u8, u8) {
    let stepped = h.p.add(off);
    let s = slice::from_raw_parts(h.p, 8);
    (*stepped, s[0], s[4], s[7])
}

#[inline(never)]
unsafe fn select_and_slice_two(
    use_first: bool,
    first: *const u32,
    second: *const u32,
    idx: usize,
) -> (u32, u32, u32) {
    let chosen = if use_first { first } else { second };
    let stepped = chosen.add(idx);
    let s = slice::from_raw_parts(chosen, 2);
    (*stepped, s[0], s[1])
}

pub fn show() {
    let a = u32::from_ne_bytes([11, 22, 33, 44]);
    let b = u32::from_ne_bytes([55, 66, 77, 88]);
    let pair = black_box(Pair { a, b });
    let tagged = black_box(TaggedHead {
        head: 909,
        label: "ok",
    });
    let fallback_arr = black_box([700u32, 800u32]);

    let p_prefix = (&pair as *const Pair) as *const u32;
    let p_tagged = (&tagged as *const TaggedHead) as *const u32;
    let p_field = ptr::addr_of!(pair.a);
    let p_bytes = (&pair as *const Pair) as *const u8;

    let zero = black_box(0usize);
    let one = black_box(1usize);

    unsafe {
        let r1 = read_pair_prefix(p_prefix, zero, one);
        let r2 = read_tagged_prefix(p_tagged, zero);
        let r3 = read_scalar_field_slot(p_field, zero, one);

        let h_pref = black_box(PtrHolder { p: p_prefix });
        let r4 = read_holder_two(h_pref, one);

        let h_field = black_box(PtrHolder { p: p_field });
        let r5 = read_holder_one(h_field, zero);

        let h_bytes = black_box(BytePtrHolder { p: p_bytes });
        let r6 = read_byte_holder(h_bytes, black_box(4usize));

        // Direct in-function `if/else` select + struct field + nested slice_from_parts.
        let local_chosen = if black_box(true) {
            p_prefix
        } else {
            fallback_arr.as_ptr()
        };
        let local_step = *local_chosen.add(one);
        let nested_raw = ptr::slice_from_raw_parts(local_chosen, 0);
        let nested_slice = slice::from_raw_parts(nested_raw as *const u32, 2);

        let r7 = select_and_slice_two(black_box(true), p_prefix, fallback_arr.as_ptr(), one);
        let r8 = select_and_slice_two(black_box(false), p_prefix, fallback_arr.as_ptr(), one);

        println!(
            "prefix={:?} tagged={:?} field={:?} holder2={:?} holder1={:?} bytes={:?} local=({},{},{}) sel=({:?},{:?})",
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            local_step,
            nested_slice[0],
            nested_slice[1],
            r7,
            r8
        );
    }
}
