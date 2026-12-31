// Regression for non-ZST empty slice (`&[u32; 0]` -> `&[u32]`) at a non-zero struct field offset
// crossing `abi_flat` slice flattening (`(buf, off, len)`) and `slice::split_at(0)`:
//   `unwindow_slice` must materialize a `$o: 0` field view (dropping `$s`) so reconstructing
//   `{ $b: s.$b, $o: s.$o, $l: 0 }` in callees or inlined `split_at(0)` preserves the +4 byte
//   offset across `ptr::addr_eq`.

use std::hint::black_box;
use std::ptr;

struct WithEmptyTail {
    head: u32,
    empty: [u32; 0],
    units: [(); 3],
}

#[inline(never)]
fn split_tail(s: &[u32]) -> &[u32] {
    let (_, tail) = s.split_at(0);
    tail
}

#[inline(never)]
fn roundtrip_slice(s: &[u32]) -> (*const u32, usize) {
    (s.as_ptr(), s.len())
}

pub fn show() {
    let s = black_box(WithEmptyTail {
        head: 9,
        empty: [],
        units: [(); 3],
    });
    let f_empty: &[u32] = &s.empty;
    let tail_inline = f_empty.split_at(0).1;
    let tail_callee = split_tail(f_empty);
    let (rt_ptr, rt_len) = roundtrip_slice(tail_callee);
    let eq_orig = ptr::addr_eq(&s.empty, f_empty);
    let eq_inline = ptr::addr_eq(&s.empty, tail_inline.as_ptr());
    let eq_callee = ptr::addr_eq(&s.empty, tail_callee.as_ptr());
    let eq_rt = ptr::addr_eq(&s.empty, rt_ptr);
    let ne_head = !ptr::addr_eq(&s.head, tail_callee.as_ptr());
    println!(
        "{eq_orig} {eq_inline} {eq_callee} {eq_rt} {ne_head} {rt_len} {}",
        s.head
    );
}
