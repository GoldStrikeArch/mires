//! Regression for `BUG-UPSTREAM-004`:
//! Nested custom DST structs (`&Foo<Foo<dyn Bar>>`, `&HasDrop<Baz<[i32]>>`, `Box<P<P<[u8]>>>`,
//! `Rc<RefCell<[isize]>>`) across both `dev` and release (`enum_repr` lockstep newtype erasure).

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::RefCell;
use core::hint::black_box;
use core::mem;

trait Bar {
    fn get(&self) -> usize;
}

impl Bar for usize {
    fn get(&self) -> usize {
        *self
    }
}

#[allow(dead_code)]
struct Foo<T: ?Sized> {
    a: u16,
    b: T,
}

struct Baz<T: ?Sized> {
    a: T,
}

#[allow(dead_code)]
struct HasDrop<T: ?Sized> {
    ptr: Box<usize>,
    data: T,
}

struct Pair<T: ?Sized> {
    tag: u8,
    tail: T,
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    // 1. Nested dyn tail: &Foo<Foo<dyn Bar>>
    let nested_dyn: Foo<Foo<usize>> = Foo {
        a: 1,
        b: Foo { a: 2, b: 17 },
    };
    let nested_dyn: &Foo<Foo<dyn Bar>> = black_box(&nested_dyn);
    assert_eq!(nested_dyn.a, 1);
    assert_eq!(nested_dyn.b.a, 2);
    assert_eq!(nested_dyn.b.b.get(), 17);

    // 2. Nested single-field struct tail under release newtype erasure: &HasDrop<Baz<[i32]>>
    let hd: HasDrop<Baz<[i32; 4]>> = HasDrop {
        ptr: Box::new(99),
        data: Baz { a: [1, 2, 3, 4] },
    };
    let hd_dst: &HasDrop<Baz<[i32]>> = black_box(&hd);
    assert_eq!(*hd_dst.ptr, 99);
    assert_eq!(&hd_dst.data.a, &[1, 2, 3, 4]);

    // 3. Box<Pair<Pair<[u8]>>> + size_of_val
    let b: Box<Pair<Pair<[u8; 3]>>> = Box::new(Pair {
        tag: 10,
        tail: Pair {
            tag: 20,
            tail: [7, 8, 9],
        },
    });
    let expected_size = mem::size_of_val(&*b);
    let b_dst: Box<Pair<Pair<[u8]>>> = black_box(b);
    assert_eq!(mem::size_of_val(&*b_dst), expected_size);
    assert_eq!(b_dst.tag, 10);
    assert_eq!(b_dst.tail.tag, 20);
    assert_eq!(&b_dst.tail.tail, &[7, 8, 9]);

    // 4. Rc<RefCell<[isize]>>
    let rc: Rc<RefCell<[isize; 3]>> = Rc::new(RefCell::new([10, 20, 30]));
    let rc_dst: Rc<RefCell<[isize]>> = black_box(rc);
    rc_dst.borrow_mut()[1] = 25;
    assert_eq!(&*rc_dst.borrow(), &[10, 25, 30]);

    print_u32(502);
}
