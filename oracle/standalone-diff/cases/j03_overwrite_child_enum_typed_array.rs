// Regression N03: 100% safe Rust enum overwrite transitioning across tracked TypedArrays and
// `Box<T>` payloads must rebind instead of calling mismatched TypedArray `.set` or keeping old slots.

use std::hint::black_box;

#[derive(Debug)]
struct Obj {
    a: u32,
    b: u32,
}

#[derive(Debug)]
enum TypedEnum {
    F64([f64; 2]),
    U8([u8; 4]),
    Boxed(Box<Obj>),
}

#[inline(never)]
fn overwrite_te(dst: &mut TypedEnum, val: TypedEnum) {
    *dst = val;
}

#[inline(never)]
fn borrow_child(e: &TypedEnum) -> u32 {
    match e {
        TypedEnum::F64(a) => black_box(a)[0] as u32,
        TypedEnum::U8(a) => black_box(a)[0] as u32,
        TypedEnum::Boxed(b) => black_box(&**b).a,
    }
}

pub fn show() {
    let mut e = black_box(TypedEnum::F64([1.5, 2.5]));
    let v0 = borrow_child(&e);
    overwrite_te(&mut e, TypedEnum::U8([10, 20, 30, 40]));
    let v1 = borrow_child(&e);
    overwrite_te(&mut e, TypedEnum::Boxed(Box::new(Obj { a: 11, b: 12 })));
    let v2 = borrow_child(&e);
    println!("v=({v0},{v1},{v2}) e={e:?}");
}
