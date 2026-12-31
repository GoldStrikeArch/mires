// panic: unwind

use std::cell::RefCell;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct Guard(u32);
impl Drop for Guard {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.0));
    }
}

struct Payload {
    id: u32,
    g: Guard,
    boom: bool,
}

impl Clone for Payload {
    fn clone(&self) -> Self {
        let partial = Guard(self.id + 500);
        if black_box(self.boom) {
            panic!("rc make_mut clone boom");
        }
        Payload {
            id: self.id + 100,
            g: partial,
            boom: false,
        }
    }
}

pub fn show() {
    LOG.with(|l| l.borrow_mut().clear());

    let mut a = Rc::new(Payload {
        id: black_box(7),
        g: Guard(7),
        boom: true,
    });
    let b = Rc::clone(&a);
    let w = Rc::downgrade(&a);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let m = Rc::make_mut(&mut a);
        m.id += 1;
    }))
    .is_err();

    let after_panic = LOG.with(|l| l.borrow().clone());
    let still_eq = Rc::ptr_eq(&a, &b);
    let sc = Rc::strong_count(&a);
    let wc = Rc::weak_count(&a);
    let weak_id = w.upgrade().map(|u| u.id);
    drop(a);
    let after_drop_a = LOG.with(|l| l.borrow().clone());
    drop(b);
    let after_drop_b = LOG.with(|l| l.borrow().clone());
    let weak_dead = w.upgrade().is_none();

    println!(
        "{panicked} {still_eq} {sc} {wc} {weak_id:?} {after_panic:?} {after_drop_a:?} {after_drop_b:?} {weak_dead}"
    );
}
