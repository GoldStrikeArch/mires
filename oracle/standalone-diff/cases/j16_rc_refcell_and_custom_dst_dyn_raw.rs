// Regression R10: `Rc<RefCell<dyn Trait>>`, `Rc<CustomDst<dyn Trait>>`, `Weak<CustomDst<dyn Trait>>`,
// and high-alignment `#[repr(align(16))]` `Arc`/`Weak` raw pointer round-trips.

use std::cell::RefCell;
use std::rc::{Rc, Weak};
use std::sync::{Arc, Weak as SyncWeak};

trait T {
    fn v(&self) -> u32;
}
struct S(u32);
impl T for S {
    #[inline(never)]
    fn v(&self) -> u32 {
        self.0
    }
}

#[repr(align(16))]
struct Aligned16(u32);
impl T for Aligned16 {
    #[inline(never)]
    fn v(&self) -> u32 {
        self.0 + 100
    }
}

#[repr(C)]
struct CustomDyn<U: ?Sized> {
    head: u32,
    inner: U,
}

pub fn show() {
    let r1: Rc<RefCell<dyn T>> = Rc::new(RefCell::new(S(11)));
    let r1_raw = Rc::into_raw(r1);
    let r1_back = unsafe { Rc::from_raw(r1_raw) };
    println!("rc_refcell_dyn={}", r1_back.borrow().v());

    let r2: Rc<CustomDyn<dyn T>> = Rc::new(CustomDyn {
        head: 7,
        inner: S(22),
    });
    let w2: Weak<CustomDyn<dyn T>> = Rc::downgrade(&r2);
    let w2_raw = Weak::into_raw(w2);
    let r2_raw = Rc::into_raw(r2);
    let r2_back = unsafe { Rc::from_raw(r2_raw) };
    let w2_back = unsafe { Weak::from_raw(w2_raw) };
    let up2 = w2_back.upgrade().expect("alive");
    println!("rc_custom_dyn=({},{})", r2_back.head, up2.inner.v());

    let a3: Arc<CustomDyn<dyn T>> = Arc::new(CustomDyn {
        head: 9,
        inner: Aligned16(33),
    });
    let wa3: SyncWeak<CustomDyn<dyn T>> = Arc::downgrade(&a3);
    let wa3_raw = SyncWeak::into_raw(wa3);
    let a3_raw = Arc::into_raw(a3);
    let a3_back = unsafe { Arc::from_raw(a3_raw) };
    let wa3_back = unsafe { SyncWeak::from_raw(wa3_raw) };
    let up3 = wa3_back.upgrade().expect("aligned arc alive");
    println!("arc_align16=({},{})", a3_back.head, up3.inner.v());
}
