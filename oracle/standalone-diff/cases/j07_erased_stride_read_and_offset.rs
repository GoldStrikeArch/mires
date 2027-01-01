// Regression R01: Type-erased scaled array pointer (`*const [u32; 2] -> *const () -> *const u32`)
// must preserve stride across dereference, `slice::from_raw_parts`, and `offset_from`.

use std::hint::black_box;
use std::slice;

#[inline(never)]
fn erase(p: *const [u32; 2]) -> *const () {
    p.cast()
}

#[inline(never)]
fn unerase_u32(p: *const ()) -> *const u32 {
    p.cast()
}

#[inline(never)]
fn unerase_u8(p: *const ()) -> *const u8 {
    p.cast()
}

pub fn show() {
    let arr = black_box([10u32, 20, 30, 40, 50, 60]);
    let p0 = arr.as_ptr();
    unsafe {
        let p_pair = p0.cast::<[u32; 2]>().add(1);
        let erased = erase(p_pair);
        let back32 = unerase_u32(erased);
        let back8 = unerase_u8(erased);
        let d_elem = back32.offset_from(p0);
        let d_byte = back32.byte_offset_from(p0);
        let d_u8 = back8.offset_from(p0.cast::<u8>());
        let val = *back32;
        let sl = slice::from_raw_parts(back32, 2);
        println!("d_elem={d_elem} d_byte={d_byte} d_u8={d_u8} val={val} sl={sl:?}");
    }
}
