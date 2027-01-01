// Regression R07: `#[repr(C)]` reverse prefix cast from a fixed-size array field `[u32; 2]`
// at offset 0 back to the enclosing struct `WithArr`.

use std::hint::black_box;

#[repr(C)]
#[derive(Debug)]
struct WithArr {
    a: [u32; 2],
    tail: u64,
}

#[inline(never)]
fn arr_to_outer(p: *mut [u32; 2]) -> *mut WithArr {
    p as *mut WithArr
}

pub fn show() {
    let mut w = black_box(WithArr {
        a: [10, 20],
        tail: 300,
    });
    let back = arr_to_outer(&mut w.a);
    unsafe {
        (*back).tail += 1;
    }
    println!("{w:?}");
}
