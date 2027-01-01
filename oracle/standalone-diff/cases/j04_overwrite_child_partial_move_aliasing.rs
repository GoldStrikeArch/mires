// Regression N04: 100% safe Rust partial move-out from an identity-preserved local (`w.text`,
// `w.inner`) followed by whole reinitialization (`w = Wrap { ... }`) must detach moved fields
// so `_overwrite_child` neither mutates nor aliases `moved_inner` / double-frees `moved_text`.

use std::hint::black_box;
use std::mem;

#[derive(Debug)]
struct Inner {
    a: u32,
    b: u32,
}

#[derive(Debug)]
struct Wrap {
    text: String,
    inner: Inner,
}

#[inline(never)]
fn overwrite_wrap(dst: &mut Wrap, val: Wrap) {
    *dst = val;
}

pub fn show() {
    let mut w = black_box(Wrap {
        text: String::from("orig"),
        inner: Inner { a: 10, b: 20 },
    });
    let _ = black_box(&w);
    let _ = black_box(&w.text);
    let _ = black_box(&w.inner);

    let moved_text = w.text;
    let moved_inner = w.inner;

    w = Wrap {
        text: String::from("NEW"),
        inner: Inner { a: 777, b: 888 },
    };
    w.inner.a += 1;

    let mut other = black_box(Wrap {
        text: String::from("x"),
        inner: Inner { a: 1, b: 2 },
    });
    let mut tmp = Inner { a: 5, b: 6 };
    mem::swap(&mut other.inner, &mut tmp);
    overwrite_wrap(
        &mut other,
        Wrap {
            text: String::from("y"),
            inner: tmp,
        },
    );

    println!("moved=({moved_text:?}, {moved_inner:?}) new={w:?} other={other:?}");
}
