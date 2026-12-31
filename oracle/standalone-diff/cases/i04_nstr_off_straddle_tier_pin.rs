// repr(release-speed): nstr=false
// repr(release-speed): host_str="off"

use std::hint::black_box;

#[inline(never)]
fn mutate_raw_bytes(s: &mut String) -> (usize, u8, u8) {
    let before_len = s.len();
    // SAFETY: replacing ASCII bytes with ASCII bytes preserves UTF-8 validity.
    let bytes = unsafe { s.as_bytes_mut() };
    let first = bytes[0];
    bytes[0] = b'Z';
    bytes[bytes.len() - 1] = b'!';
    let last = bytes[bytes.len() - 1];
    (before_len, first, last)
}

pub fn show() {
    let mut s = black_box(String::from("a:🪐ö:b"));
    let snap = s.clone();
    let before_b = s.as_bytes()[0];
    let info = mutate_raw_bytes(&mut s);
    let after_b = s.as_bytes()[0];
    let slice_mid = &s[2..8];
    println!("{snap} {before_b} {info:?} {after_b} {s} {slice_mid}");
}
