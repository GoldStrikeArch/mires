// Regression R09: `#[repr(C)]` reverse prefix casts from BYTE_LAYOUT union, `bool`, and `f64`
// offset-0 fields back to their enclosing structs.

use std::hint::black_box;

#[repr(C)]
#[derive(Clone, Copy)]
union Pod8 {
    val: u64,
    bytes: [u8; 8],
}

#[repr(C)]
struct WithUnion {
    u: Pod8,
    tail: u64,
}

#[repr(C)]
#[derive(Debug)]
struct WithBool {
    b: bool,
    tail: u32,
}

#[repr(C)]
#[derive(Debug)]
struct WithF64 {
    f: f64,
    tail: u32,
}

#[inline(never)]
fn union_to_outer(p: *mut Pod8) -> *mut WithUnion {
    p as *mut WithUnion
}
#[inline(never)]
fn bool_to_outer(p: *mut bool) -> *mut WithBool {
    p as *mut WithBool
}
#[inline(never)]
fn f64_to_outer(p: *mut f64) -> *mut WithF64 {
    p as *mut WithF64
}

pub fn show() {
    let mut wu = black_box(WithUnion {
        u: Pod8 {
            val: 0x1122_3344_5566_7788,
        },
        tail: 999,
    });
    let pu: *mut Pod8 = &mut wu.u;
    unsafe {
        (*pu).bytes[0] = 0xAA;
        let back = union_to_outer(pu);
        (*back).tail += 1;
        println!("union u={:#x} tail={}", wu.u.val, wu.tail);
    }
    let mut wb = black_box(WithBool { b: true, tail: 55 });
    let pb: *mut bool = &mut wb.b;
    unsafe {
        *pb = false;
        let back = bool_to_outer(pb);
        (*back).tail += 100;
    }
    let mut wf = black_box(WithF64 { f: 3.5, tail: 77 });
    let pf: *mut f64 = &mut wf.f;
    unsafe {
        *pf = -7.25;
        let back = f64_to_outer(pf);
        (*back).tail += 200;
    }
    println!("wb={wb:?} wf={wf:?}");
}
