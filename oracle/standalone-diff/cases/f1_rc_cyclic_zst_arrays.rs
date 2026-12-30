use std::{ptr, rc::Rc, sync::Arc};

fn arc_empty() -> u32 {
    let mut p = ptr::null();
    let r: Arc<[u32; 0]> = Arc::new_cyclic(|w| {
        p = w.as_ptr();
        []
    });
    let q = Arc::as_ptr(&r);
    let w = Arc::downgrade(&r);
    let bits =
        ptr::eq(p, q) as u32 + 2 * ptr::eq(p, w.as_ptr()) as u32 + 4 * ptr::eq(q, &*r) as u32;
    drop(r);
    bits + 8 * ptr::eq(q, w.as_ptr()) as u32
}

fn rc_array() -> bool {
    let mut p = ptr::null();
    let r: Rc<[u32; 3]> = Rc::new_cyclic(|w| {
        p = w.as_ptr();
        [1, 2, 3]
    });
    ptr::eq(p, Rc::as_ptr(&r)) && ptr::eq(p, &*r)
}

fn rc_empty() -> bool {
    let mut p = ptr::null();
    let r: Rc<[u32; 0]> = Rc::new_cyclic(|w| {
        p = w.as_ptr();
        []
    });
    ptr::eq(p, Rc::as_ptr(&r))
}

fn rc_unit() -> bool {
    let mut p = ptr::null();
    let r: Rc<()> = Rc::new_cyclic(|w| {
        p = w.as_ptr();
    });
    ptr::eq(p, Rc::as_ptr(&r))
}

fn rc_zst() -> bool {
    let mut p = ptr::null();
    let r: Rc<[(); 3]> = Rc::new_cyclic(|w| {
        p = w.as_ptr();
        [(); 3]
    });
    ptr::eq(p, Rc::as_ptr(&r))
}

pub fn show() {
    println!(
        "{} {} {} {} {}",
        arc_empty(),
        rc_array(),
        rc_empty(),
        rc_unit(),
        rc_zst()
    );
}
