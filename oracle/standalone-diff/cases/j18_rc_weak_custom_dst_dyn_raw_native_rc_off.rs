// Regression R12 + G14 under `MIRES_NATIVE_RC=0`: `Rc`/`Weak<CustomDyn<dyn T>>` raw round-trips
// and `Rc`/`Arc<[u32; 0]>` unsized slice pointer identity with NativeRc disabled.
// env: MIRES_NATIVE_RC=0

use std::hint::black_box;
use std::ptr;
use std::rc::{Rc, Weak};
use std::sync::Arc;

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

#[repr(C)]
struct CustomDyn<U: ?Sized> {
    head: u32,
    inner: U,
}

pub fn show() {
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

    let rc_arr: Rc<[u32; 0]> = Rc::new(black_box([]));
    let rc_slice: Rc<[u32]> = rc_arr.clone();
    let arc_arr: Arc<[u32; 0]> = Arc::new(black_box([]));
    let arc_slice: Arc<[u32]> = arc_arr.clone();
    println!(
        "rc_custom_dyn=({},{}) eq=({},{})",
        r2_back.head,
        up2.inner.v(),
        ptr::addr_eq(Rc::as_ptr(&rc_arr), Rc::as_ptr(&rc_slice)),
        ptr::addr_eq(Arc::as_ptr(&arc_arr), Arc::as_ptr(&arc_slice))
    );
}
