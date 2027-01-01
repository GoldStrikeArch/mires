// Regression R05: `alloc(Layout::array::<PodStruct>(2))` -> `ptr::write` ->
// `slice::from_raw_parts(p as *const u8, sz)` must view POD struct allocations as byte slices.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr;
use std::slice;

#[repr(C)]
#[derive(Clone, Copy)]
struct NoPad8 {
    a: u32,
    b: u32,
}

pub fn show() {
    let layout = Layout::array::<NoPad8>(2).unwrap();
    let p = unsafe { alloc(layout) as *mut NoPad8 };
    unsafe {
        ptr::write(p.add(0), NoPad8 { a: 1, b: 2 });
        ptr::write(p.add(1), NoPad8 { a: 3, b: 4 });
        let bs = slice::from_raw_parts(p as *const u8, layout.size());
        let sum: u32 = bs.iter().map(|&b| u32::from(b)).sum();
        println!("len={} sum={sum}", bs.len());
        dealloc(p as *mut u8, layout);
    }
}
