use std::hint::black_box;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

struct WithZst {
    head: u32,
    empty: [u32; 0],
    units: [(); 3],
}

pub fn show() {
    // Minimal 5-line raw-pointer empty-array coercion repro.
    let a = black_box([0u32; 0]);
    let p = ptr::from_ref(&a);
    let q: *const [u32] = p;
    let raw_eq = ptr::addr_eq(p, q);
    let raw_len = q.len();

    // Shared reference &[u32; 0] -> &[u32].
    let r: &[u32] = &a;
    let ref_eq = ptr::addr_eq(&a, r);

    // Zero-sized element arrays [(); 0] and [(); 3].
    let z0 = black_box([(); 0]);
    let zp0 = ptr::from_ref(&z0);
    let zq0: *const [()] = zp0;
    let z0_eq = ptr::addr_eq(zp0, zq0) && ptr::addr_eq(&z0, &z0 as &[()]);

    let z3 = black_box([(); 3]);
    let zp3 = ptr::from_ref(&z3);
    let zq3: *const [()] = zp3;
    let zr3: &[()] = &z3;
    let [_, rest @ ..] = zr3 else { unreachable!() };
    let z3_eq = ptr::addr_eq(zp3, zq3)
        && zq3.len() == 3
        && ptr::addr_eq(&z3, zr3)
        && ptr::addr_eq(zr3.as_ptr(), rest.as_ptr())
        && rest.len() == 2;

    // ZST array fields inside a non-ZST struct preserve field byte offset.
    let s = black_box(WithZst {
        head: 9,
        empty: [],
        units: [(); 3],
    });
    let f_empty_eq = ptr::addr_eq(&s.empty, &s.empty as &[u32]);
    let f_units_eq = ptr::addr_eq(&s.units, &s.units as &[()]);

    // Heap / smart-pointer unsizing for [u32; 0] and [(); 3].
    let b0: Box<[u32; 0]> = black_box(Box::new([]));
    let pb0 = Box::as_ptr(&b0);
    let sb0: Box<[u32]> = b0;
    let box_eq = ptr::addr_eq(pb0, Box::as_ptr(&sb0)) && sb0.len() == 0;

    let rc_z3: Rc<[(); 3]> = black_box(Rc::new([(); 3]));
    let prc_z3 = Rc::as_ptr(&rc_z3);
    let src_z3: Rc<[()]> = rc_z3;
    let rc_z3_eq = ptr::addr_eq(prc_z3, Rc::as_ptr(&src_z3)) && src_z3.len() == 3;

    let arc_z3: Arc<[(); 3]> = black_box(Arc::new([(); 3]));
    let parc_z3 = Arc::as_ptr(&arc_z3);
    let sarc_z3: Arc<[()]> = arc_z3;
    let arc_z3_eq = ptr::addr_eq(parc_z3, Arc::as_ptr(&sarc_z3)) && sarc_z3.len() == 3;

    let raw_sl = unsafe { std::slice::from_raw_parts(p as *const u32, 0) };
    let from_parts_eq = ptr::addr_eq(p, raw_sl.as_ptr()) && raw_sl.is_empty();

    println!(
        "{raw_eq} {raw_len} {ref_eq} {z0_eq} {z3_eq} {f_empty_eq} {f_units_eq} {box_eq} {rc_z3_eq} {arc_z3_eq} {from_parts_eq} {}",
        s.head
    );
}
