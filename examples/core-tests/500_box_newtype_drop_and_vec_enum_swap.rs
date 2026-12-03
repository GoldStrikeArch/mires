//! Regression for `BUG-UPSTREAM-001` and `NEW_BUG_VEC_ENUM_SWAP_RELEASE`:
//! - `Box<Newtype(Box<T>)>` / `Box<Option<Box<T>>>` / `Box<[Box<T>; 2]>` drop glue must not
//!   double-dereference inner `Box` pointers under release newtype erasure / niche unboxing.
//! - `Vec<Enum>::swap` on an `IntTag`-specialized enum must keep `MaybeUninit<Enum>` in a boxed
//!   cell (`is_indirect = false` on `crosses_transparent_union`) rather than emitting `__rt.box(void 0)`.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use core::cell::Cell;
use core::hint::black_box;

struct CountedDrop {
    drops: Rc<Cell<u32>>,
    val: u32,
}

impl Drop for CountedDrop {
    fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
    }
}

struct TestFn {
    func: Box<dyn FnMut() + 'static>,
}

struct InnerBox(Box<CountedDrop>);
struct OuterBox(Box<InnerBox>);

#[derive(Debug, PartialEq)]
enum E {
    A,
    B(String),
    C(i32),
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    // 1. Box<Newtype(Box<dyn FnMut()>)> (BUG-UPSTREAM-001: issue-11515)
    let called = Rc::new(Cell::new(0u32));
    {
        let c = Rc::clone(&called);
        let closure: Box<dyn Fn() + 'static> = Box::new(move || c.set(c.get() + 1));
        let mut t = black_box(Box::new(TestFn { func: closure }));
        (t.func)();
    }
    assert_eq!(called.get(), 1);

    // 2. Nested Box<OuterBox(Box<InnerBox(Box<CountedDrop>)>)> (BUG-UPSTREAM-001: box.rs)
    let drops = Rc::new(Cell::new(0u32));
    {
        let b = black_box(Box::new(OuterBox(Box::new(InnerBox(Box::new(
            CountedDrop {
                drops: Rc::clone(&drops),
                val: 42,
            },
        ))))));
        assert_eq!((b.0).0.val, 42);
    }
    assert_eq!(drops.get(), 1);

    // 3. Box<Option<Box<CountedDrop>>> and Box<[Box<CountedDrop>; 2]>
    {
        let opt_box: Box<Option<Box<CountedDrop>>> =
            black_box(Box::new(Some(Box::new(CountedDrop {
                drops: Rc::clone(&drops),
                val: 7,
            }))));
        assert_eq!(opt_box.as_ref().as_ref().unwrap().val, 7);
        let arr_box: Box<[Box<CountedDrop>; 2]> = black_box(Box::new([
            Box::new(CountedDrop {
                drops: Rc::clone(&drops),
                val: 1,
            }),
            Box::new(CountedDrop {
                drops: Rc::clone(&drops),
                val: 2,
            }),
        ]));
        assert_eq!(arr_box[0].val + arr_box[1].val, 3);
    }
    assert_eq!(drops.get(), 4);

    // 4. Vec<Enum>::swap on IntTag-specialized enum (NEW_BUG_VEC_ENUM_SWAP_RELEASE)
    let mut v = black_box(vec![E::A, E::B(String::from("hi")), E::C(7)]);
    v.swap(0, 1);
    assert_eq!(v, vec![E::B(String::from("hi")), E::A, E::C(7)]);
    v.swap(1, 2);
    assert_eq!(v, vec![E::B(String::from("hi")), E::C(7), E::A]);
    v.reverse();
    assert_eq!(v, vec![E::A, E::C(7), E::B(String::from("hi"))]);

    print_u32(500);
}
