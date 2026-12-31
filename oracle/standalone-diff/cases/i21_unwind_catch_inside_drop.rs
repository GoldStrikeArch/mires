// panic: unwind

use std::cell::RefCell;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct CatchingGuard(u32);

impl Drop for CatchingGuard {
    fn drop(&mut self) {
        let was_panicking = std::thread::panicking();
        LOG.with(|l| l.borrow_mut().push(self.0 * 10 + u32::from(was_panicking)));
        // Catching a nested panic inside Drop during unwind is legal and must NOT abort!
        let inner = catch_unwind(AssertUnwindSafe(|| {
            if black_box(true) {
                panic!("inner drop panic {}", self.0);
            }
        }));
        LOG.with(|l| {
            l.borrow_mut()
                .push(self.0 * 100 + u32::from(inner.is_err()))
        });
    }
}

pub fn show() {
    LOG.with(|l| l.borrow_mut().clear());

    let outer = catch_unwind(AssertUnwindSafe(|| {
        let _g1 = CatchingGuard(1);
        let _g2 = CatchingGuard(2);
        if black_box(true) {
            panic!("outer boom");
        }
    }));

    let still_panicking = std::thread::panicking();
    let log = LOG.with(|l| l.borrow().clone());
    println!("{} {still_panicking} {log:?}", outer.is_err());
}
