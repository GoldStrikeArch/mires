// Regression N01: `physical_slots` 2-lane scalarization and `offset.rs` must gate
// `NativeVecAsPtr` / `NativeVecAsMutPtr` on `is_native_vec_ty` so a disqualified empty
// `Vec::new().as_ptr()` (dangling numeric address) does not unpack `{ $b: undefined, $o: NaN }`.

use std::alloc::{alloc, Layout};
use std::hint::black_box;

#[inline(never)]
fn make_vec_from_alloc() -> Vec<u32> {
    let layout = Layout::array::<u32>(2).unwrap();
    unsafe {
        let p = alloc(layout) as *mut u32;
        p.add(0).write(10);
        p.add(1).write(20);
        Vec::from_raw_parts(p, 2, 2)
    }
}

#[inline(never)]
fn scan_empty_vec(v: &Vec<u32>) -> (bool, isize) {
    let base = v.as_ptr();
    let end = unsafe { base.add(v.len()) };
    let mut p = base;
    while p != end {
        p = unsafe { p.add(1) };
    }
    (p == end, unsafe { p.offset_from(base) })
}

pub fn show() {
    let built = make_vec_from_alloc();
    let empty: Vec<u32> = black_box(Vec::new());
    println!("{:?} {:?}", built, scan_empty_vec(&empty));
}
