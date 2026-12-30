use std::{hint::black_box, ptr, rc::Rc};

#[derive(Clone)]
struct Item<'a> {
    vals: [[u32; 2]; 2],
    data: &'a [u32; 2],
}

fn detached_bits() -> u32 {
    let bytes = black_box([9, 10]);
    let mut r = Rc::new(Item {
        vals: [[1, 2], [3, black_box(4)]],
        data: &bytes,
    });
    let w = Rc::downgrade(&r);
    let before = ptr::from_ref(&r.vals[1]);
    Rc::make_mut(&mut r).vals[1][1] += 1;

    (!ptr::eq(before, &r.vals[1])) as u32
        + 2 * ptr::eq(r.data, &bytes) as u32
        + 4 * w.upgrade().is_none() as u32
        + 8 * (r.vals[1][1] == 5) as u32
}

fn plain_nested() -> bool {
    let mut r = Rc::new([[1, 2], [3, black_box(4)]]);
    let w = Rc::downgrade(&r);
    let before = ptr::from_ref(&r[1]);
    Rc::make_mut(&mut r)[1][1] += 1;
    !ptr::eq(before, &r[1]) && w.upgrade().is_none() && r[1][1] == 5
}

pub fn show() {
    println!("{} {}", detached_bits(), plain_nested());
}
