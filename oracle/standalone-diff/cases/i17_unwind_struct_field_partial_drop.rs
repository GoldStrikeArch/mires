// panic: unwind

use std::cell::RefCell;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct Guard(u32);
impl Drop for Guard {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.0));
    }
}

#[allow(dead_code)]
struct FourFields {
    a: Guard,
    b: Guard,
    c: Guard,
    d: Guard,
}

#[allow(dead_code)]
enum VariantBox {
    Empty,
    Full { x: Guard, y: Guard, z: Guard },
}

fn make_guard(id: u32, boom: bool) -> Guard {
    if black_box(boom) {
        panic!("field init boom {id}");
    }
    Guard(id)
}

pub fn show() {
    LOG.with(|l| l.borrow_mut().clear());

    // 1. Struct literal partial init panic -> earlier fields dropped in reverse init order.
    let s_err = catch_unwind(AssertUnwindSafe(|| {
        let _s = FourFields {
            a: make_guard(1, false),
            b: make_guard(2, false),
            c: make_guard(3, true),
            d: make_guard(4, false),
        };
    }))
    .is_err();
    let after_struct = LOG.with(|l| l.borrow().clone());

    // 2. Tuple partial init panic.
    let t_err = catch_unwind(AssertUnwindSafe(|| {
        let _t = (
            make_guard(10, false),
            make_guard(11, false),
            make_guard(12, true),
        );
    }))
    .is_err();
    let after_tuple = LOG.with(|l| l.borrow().clone());

    // 3. Enum variant partial init panic.
    let e_err = catch_unwind(AssertUnwindSafe(|| {
        let _e = VariantBox::Full {
            x: make_guard(20, false),
            y: make_guard(21, false),
            z: make_guard(22, true),
        };
    }))
    .is_err();
    let after_enum = LOG.with(|l| l.borrow().clone());

    println!("{s_err} {after_struct:?} | {t_err} {after_tuple:?} | {e_err} {after_enum:?}");
}
