// Regression R04: `Weak<RefCell<dyn Trait>>::into_raw` -> `Weak::from_raw` -> `upgrade()`
// must recover the enclosing `RcInner` slot across nested DST projections.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

trait Counter {
    fn get(&self) -> u32;
    fn inc(&mut self);
}

struct Val(u32);
impl Counter for Val {
    #[inline(never)]
    fn get(&self) -> u32 {
        self.0
    }
    #[inline(never)]
    fn inc(&mut self) {
        self.0 += 1;
    }
}

pub fn show() {
    let rc: Rc<RefCell<dyn Counter>> = Rc::new(RefCell::new(Val(10)));
    let w: Weak<RefCell<dyn Counter>> = Rc::downgrade(&rc);
    let raw = Weak::into_raw(w);
    rc.borrow_mut().inc();
    let w2 = unsafe { Weak::from_raw(raw) };
    let up = w2.upgrade().expect("strong Rc is still alive");
    println!("val={}", up.borrow().get());
}
