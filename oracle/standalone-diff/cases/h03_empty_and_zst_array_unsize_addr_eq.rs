use std::cell::Cell;
use std::hint::black_box;
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

thread_local! {
    static ZST_DROPS: Cell<u32> = const { Cell::new(0) };
}

struct ZstDrop;
impl Drop for ZstDrop {
    fn drop(&mut self) {
        ZST_DROPS.with(|c| c.set(c.get() + 1));
    }
}

struct WithZst {
    head: u32,
    empty: [u32; 0],
    units: [(); 3],
}

struct Wrap<T: ?Sized> {
    head: u32,
    tail: T,
}

struct ZstWrap<T: ?Sized> {
    tail: T,
}

#[inline(never)]
fn tail_units(s: &[()]) -> &[()] {
    let [_, rest @ ..] = s else { unreachable!() };
    rest
}

#[inline(never)]
fn to_elem(p: *const [u32; 0]) -> *const u32 {
    p as *const u32
}

pub fn show() {
    ZST_DROPS.with(|c| c.set(0));

    // Minimal 5-line raw-pointer empty-array coercion repro + thin cast.
    let a = black_box([0u32; 0]);
    let p = ptr::from_ref(&a);
    let q: *const [u32] = p;
    let raw_eq = ptr::addr_eq(p, q) && ptr::addr_eq(p, to_elem(p));
    let raw_len = q.len();

    // Shared reference &[u32; 0] -> &[u32].
    let r: &[u32] = &a;
    let ref_eq = ptr::addr_eq(&a, r);

    // Zero-sized element arrays [(); 0] and [(); 3], including fast_dev subslice & indexing.
    let z0 = black_box([(); 0]);
    let zp0 = ptr::from_ref(&z0);
    let zq0: *const [()] = zp0;
    let z0_eq = ptr::addr_eq(zp0, zq0) && ptr::addr_eq(&z0, &z0 as &[()]);

    let z3 = black_box([(); 3]);
    let zp3 = ptr::from_ref(&z3);
    let zq3: *const [()] = zp3;
    let zr3: &[()] = &z3;
    let rest = tail_units(zr3);
    let z3_eq = ptr::addr_eq(zp3, zq3)
        && zq3.len() == 3
        && ptr::addr_eq(&z3, zr3)
        && ptr::addr_eq(&z3, &zr3[0])
        && ptr::addr_eq(zr3.as_ptr(), rest.as_ptr())
        && rest.len() == 2;

    // ZST array fields inside a non-ZST struct preserve field byte offset, iter, split_at, and index.
    let s = black_box(WithZst {
        head: 9,
        empty: [],
        units: [(); 3],
    });
    let f_empty: &[u32] = &s.empty;
    let (_, f_empty_tail) = f_empty.split_at(0);
    let f_empty_eq = ptr::addr_eq(&s.empty, f_empty)
        && f_empty.iter().count() == 0
        && ptr::addr_eq(&s.empty, f_empty_tail.as_ptr());
    let f_units: &[()] = &s.units;
    let f_units_eq = ptr::addr_eq(&s.units, f_units)
        && ptr::addr_eq(&s.units, &f_units[0])
        && !ptr::addr_eq(&s.head, f_units);

    // Tuple ZST fields preserve non-zero byte offset.
    let tup = black_box((9u32, [(); 3], [0u32; 0]));
    let tup_u: &[()] = &tup.1;
    let tup_e: &[u32] = &tup.2;
    let tup_eq = ptr::addr_eq(&tup.1, tup_u)
        && !ptr::addr_eq(&tup.0, tup_u)
        && ptr::addr_eq(&tup.2, tup_e)
        && tup_e.iter().count() == 0;

    // Custom DST structs with ZST and empty-array tails preserve offset and provenance.
    let wu = black_box(Wrap {
        head: 42,
        tail: [(); 3],
    });
    let wu_u: &Wrap<[()]> = &wu;
    let w0 = black_box(Wrap {
        head: 55,
        tail: [0u32; 0],
    });
    let w0_u: &Wrap<[u32]> = &w0;
    let zw0 = black_box(ZstWrap { tail: [0u32; 0] });
    let zw0_u: &ZstWrap<[u32]> = &zw0;
    let dst_eq = ptr::addr_eq(&wu.tail, wu_u.tail.as_ptr())
        && !ptr::addr_eq(&wu_u.head, wu_u.tail.as_ptr())
        && wu_u.tail.len() == 3
        && ptr::addr_eq(&w0.tail, w0_u.tail.as_ptr())
        && !ptr::addr_eq(&w0_u.head, w0_u.tail.as_ptr())
        && w0_u.tail.is_empty()
        && ptr::addr_eq(&zw0.tail, zw0_u.tail.as_ptr())
        && zw0_u.tail.is_empty();

    // Heap / smart-pointer unsizing for [u32; 0], [(); 3], and Drop ZST arrays.
    let b0: Box<[u32; 0]> = black_box(Box::new([]));
    let pb0 = Box::as_ptr(&b0);
    let sb0: Box<[u32]> = b0;
    let box_eq = ptr::addr_eq(pb0, Box::as_ptr(&sb0)) && sb0.len() == 0;

    let bd: Box<[ZstDrop; 4]> = black_box(Box::new([ZstDrop, ZstDrop, ZstDrop, ZstDrop]));
    let pbd = Box::as_ptr(&bd);
    let sbd: Box<[ZstDrop]> = bd;
    let box_zst_eq = ptr::addr_eq(pbd, Box::as_ptr(&sbd)) && sbd.len() == 4;
    drop(sbd);

    let rcd: Rc<[ZstDrop; 3]> = black_box(Rc::new([ZstDrop, ZstDrop, ZstDrop]));
    let prcd = Rc::as_ptr(&rcd);
    let srcd: Rc<[ZstDrop]> = rcd;
    let rc_zst_eq = ptr::addr_eq(prcd, Rc::as_ptr(&srcd)) && srcd.len() == 3;
    drop(srcd);

    let arc_z3: Arc<[(); 3]> = black_box(Arc::new([(); 3]));
    let parc_z3 = Arc::as_ptr(&arc_z3);
    let sarc_z3: Arc<[()]> = arc_z3;
    let arc_z3_eq = ptr::addr_eq(parc_z3, Arc::as_ptr(&sarc_z3)) && sarc_z3.len() == 3;

    let raw_sl = unsafe { std::slice::from_raw_parts(p as *const u32, 0) };
    let from_parts_eq = ptr::addr_eq(p, raw_sl.as_ptr()) && raw_sl.is_empty();

    let drops = ZST_DROPS.with(Cell::get);
    println!(
        "{raw_eq} {raw_len} {ref_eq} {z0_eq} {z3_eq} {f_empty_eq} {f_units_eq} {tup_eq} {dst_eq} {box_eq} {box_zst_eq} {rc_zst_eq} {arc_z3_eq} {from_parts_eq} {drops} {}",
        s.head
    );
}
