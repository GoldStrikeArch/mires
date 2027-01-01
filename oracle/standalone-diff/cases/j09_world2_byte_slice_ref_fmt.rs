// Regression R03: Under `MIRES_WORLD2_RAW=1`, passing `&bs[i]` from a World-2 linear byte slice
// into `Display::fmt` (erased fn pointer) must propagate World-2 into `<u8 as Display>::fmt`.
// env: MIRES_WORLD2_RAW=1

use std::alloc::{alloc, dealloc, Layout};
use std::ptr;
use std::slice;

#[inline(never)]
fn check_w2_bytes() {
    let layout = Layout::array::<u32>(2).unwrap();
    let p = unsafe { alloc(layout) as *mut u32 };
    unsafe {
        ptr::write(p.add(0), 0x0102_0304u32);
        ptr::write(p.add(1), 0x0506_0708u32);
        let bs = slice::from_raw_parts(p as *const u8, layout.size());
        let sum: u32 = bs.iter().map(|&b| u32::from(b)).sum();
        println!("sum={sum} b0={} b7={}", bs[0], bs[bs.len() - 1]);
        dealloc(p as *mut u8, layout);
    }
}

pub fn show() {
    check_w2_bytes();
}
