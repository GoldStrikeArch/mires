// Regression R02: Passing `&bs[i]` from a retyped raw-alloc `&[u8]` byte slice into
// `Display::fmt` (transmuted erased fn pointer) must preserve raw byte reads in release profiles.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr;
use std::slice;

#[inline(never)]
fn check_u32_bytes() {
    let layout = Layout::array::<u32>(2).unwrap();
    let p = unsafe { alloc(layout) as *mut u32 };
    unsafe {
        ptr::write(p.add(0), 0x0102_0304u32);
        ptr::write(p.add(1), 0x0506_0708u32);
        let bs = slice::from_raw_parts(p as *const u8, layout.size());
        let sum: u32 = bs.iter().map(|&b| u32::from(b)).sum();
        let copy_b0: u8 = bs[0];
        let copy_blast: u8 = bs[bs.len() - 1];
        println!(
            "sum={sum} direct=({},{}) copy=({copy_b0},{copy_blast}) vec={:?}",
            bs[0],
            bs[bs.len() - 1],
            bs.to_vec()
        );
        dealloc(p as *mut u8, layout);
    }
}

pub fn show() {
    check_u32_bytes();
}
