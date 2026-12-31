// Regression for `#[repr(C)]` 1-level & nested prefix reverse casts (including homogeneous
// POD inner structs and tuple structs) and `expose_provenance` round-trips on unboxed arrays.

use std::hint::black_box;

#[repr(C)]
struct Inner {
    first: u32,
    second: u32,
}

#[repr(C)]
struct Outer {
    inner: Inner,
    tail: u64,
}

#[repr(C)]
struct InnerTuple(u32, u32);

#[repr(C)]
struct OuterTuple(InnerTuple, u64);

#[inline(never)]
fn test_stack_prefix_casts(a: u32, b: u32, t: u64) -> (u32, u32, u64) {
    let mut o = Outer {
        inner: Inner {
            first: a,
            second: b,
        },
        tail: t,
    };
    // 1-level reverse cast: `*mut Inner -> *mut Outer`
    let pi: *mut Inner = &mut o.inner;
    unsafe {
        let po = pi as *mut Outer;
        (*po).tail = (*po).tail.wrapping_add(10);
        (*po).inner.second = (*po).inner.second.wrapping_add(1);
    }
    // 2-level nested reverse cast through homogeneous POD `Inner`: `*mut u32 -> *mut Inner -> *mut Outer`
    let pf: *mut u32 = &mut o.inner.first;
    unsafe {
        let pi2 = pf as *mut Inner;
        (*pi2).second = (*pi2).second.wrapping_add(2);
        let po2 = pf as *mut Outer;
        (*po2).tail = (*po2).tail.wrapping_add(20);
        (*po2).inner.first = (*po2).inner.first.wrapping_add(3);
    }
    (o.inner.first, o.inner.second, o.tail)
}

#[inline(never)]
fn test_box_and_tuple_prefix_casts(a: u32, b: u32, t: u64) -> (u32, u32, u64, u32, u32, u64) {
    let mut bo = Box::new(Outer {
        inner: Inner {
            first: a,
            second: b,
        },
        tail: t,
    });
    let pf: *mut u32 = &mut bo.inner.first;
    unsafe {
        let po = pf as *mut Outer;
        (*po).tail = (*po).tail.wrapping_add(100);
        (*po).inner.second = (*po).inner.second.wrapping_add(5);
    }

    let mut ot = OuterTuple(InnerTuple(a, b), t);
    let ptf: *mut u32 = &mut ot.0 .0;
    unsafe {
        let pot = ptf as *mut OuterTuple;
        (*pot).1 = (*pot).1.wrapping_add(50);
        (*pot).0 .1 = (*pot).0 .1.wrapping_add(7);
    }
    (
        bo.inner.first,
        bo.inner.second,
        bo.tail,
        ot.0 .0,
        ot.0 .1,
        ot.1,
    )
}

#[inline(never)]
fn test_exposed_provenance_arrays(v: [u32; 4]) -> ([u32; 4], [[u32; 2]; 2]) {
    let mut bx = Box::new(v);
    let exposed = bx.as_mut_ptr().wrapping_add(2).expose_provenance();
    unsafe {
        let p = std::ptr::with_exposed_provenance_mut::<u32>(exposed);
        *p = (*p).wrapping_add(79);
    }

    let mut nested = [[v[0], v[1]], [v[2], v[3]]];
    let n_exp = (&mut nested[1][1] as *mut u32).expose_provenance();
    unsafe {
        let np = std::ptr::with_exposed_provenance_mut::<u32>(n_exp);
        *np = (*np).wrapping_add(33);
    }
    (*bx, nested)
}

pub fn show() {
    let s = test_stack_prefix_casts(black_box(10), black_box(20), black_box(30));
    let bt = test_box_and_tuple_prefix_casts(black_box(4), black_box(5), black_box(6));
    let exp = test_exposed_provenance_arrays(black_box([7, 8, 9, 10]));
    println!("{s:?} {bt:?} {exp:?}");
}
