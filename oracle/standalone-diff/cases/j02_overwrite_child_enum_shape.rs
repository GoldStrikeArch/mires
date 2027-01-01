// Regression N02: 100% safe Rust enum overwrite changing tracked payload container shape
// (`[u8; 4]` -> `PlainObj`) must rebind instead of recursing `__rt.overwrite` across shapes.

use std::hint::black_box;

#[derive(Debug)]
struct PlainObj {
    a: u32,
    b: u32,
}

#[derive(Debug)]
enum Shape {
    U8([u8; 4]),
    Obj(PlainObj),
}

#[inline(never)]
fn overwrite_shape(dst: &mut Shape, val: Shape) {
    *dst = val;
}

#[inline(never)]
fn borrow_child(e: &Shape) -> u32 {
    match e {
        Shape::U8(a) => black_box(a)[0] as u32,
        Shape::Obj(o) => black_box(o).a,
    }
}

pub fn show() {
    let mut e = black_box(Shape::U8([5, 6, 7, 8]));
    let b0 = borrow_child(&e);
    overwrite_shape(&mut e, Shape::Obj(PlainObj { a: 42, b: 99 }));
    println!("b0={b0} e={e:?}");
}
