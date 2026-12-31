// repr(release-speed): /w2=Active/

use std::alloc::{alloc, dealloc, realloc, Layout};
use std::hint::black_box;

#[inline(never)]
fn roundtrip_raw_buf(n: usize) -> (u32, u32, usize) {
    let layout = Layout::array::<u32>(n).unwrap();
    // SAFETY: `n >= 4`, non-zero layout, initialized before reading, freed with matching layout.
    unsafe {
        let p = alloc(layout) as *mut u32;
        assert!(!p.is_null());
        for i in 0..n {
            p.add(i).write((i as u32) * 3 + 1);
        }
        let before = p.add(1).read() + p.add(n - 1).read();
        let new_n = n * 2;
        let new_layout = Layout::array::<u32>(new_n).unwrap();
        let p2 = realloc(p as *mut u8, layout, new_layout.size()) as *mut u32;
        assert!(!p2.is_null());
        for i in n..new_n {
            p2.add(i).write((i as u32) * 5 + 2);
        }
        p2.add(1).write(99);
        let bytes = std::slice::from_raw_parts(p2 as *const u8, new_layout.size());
        let byte_sum = bytes.iter().fold(0u32, |a, &b| a.wrapping_add(b as u32));
        let after = p2.add(1).read() + p2.add(new_n - 1).read();
        dealloc(p2 as *mut u8, new_layout);
        (before, after, byte_sum as usize)
    }
}

pub fn show() {
    let mut w1 = vec![black_box(10u32), 20, 30];
    let raw = roundtrip_raw_buf(black_box(4));
    w1.push(raw.1);
    println!("{raw:?} {w1:?}");
}
