//! Regression for `MIRES-012`:
//! `Rc::make_mut` and `Arc::make_mut` across unique strong, shared strong (clone), and unique
//! strong with live `Weak` references (steal/move via `UniqueRcUninit::data_ptr` /
//! `UniqueArcUninit::data_ptr`), covering indirect aggregates, scalars, bytes, ZSTs, and slices.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use core::hint::black_box;

#[no_mangle]
pub extern "C" fn rust_entry() {
    // 1. Rc<(String, u32)>: unique, shared strong, and unique strong + live Weak.
    let mut r_uniq = black_box(Rc::new((String::from("hi"), 10u32)));
    let m = Rc::make_mut(&mut r_uniq);
    m.0.push_str("!");
    m.1 += 5;
    assert_eq!(r_uniq.0.as_str(), "hi!");
    assert_eq!(r_uniq.1, 15);

    let mut r_shared = black_box(Rc::new((String::from("alpha"), 20u32)));
    let r_other = Rc::clone(&r_shared);
    {
        let m2 = Rc::make_mut(&mut r_shared);
        m2.0.push_str("_mod");
        m2.1 += 7;
    }
    assert_eq!(r_other.0.as_str(), "alpha");
    assert_eq!(r_other.1, 20);
    assert_eq!(r_shared.0.as_str(), "alpha_mod");
    assert_eq!(r_shared.1, 27);

    let mut r_weak_owner = black_box(Rc::new((String::from("move_me"), 42u32)));
    let r_weak = Rc::downgrade(&r_weak_owner);
    assert!(r_weak.upgrade().is_some());
    {
        let m3 = Rc::make_mut(&mut r_weak_owner);
        m3.0.push('!');
        m3.1 += 1;
    }
    assert!(r_weak.upgrade().is_none());
    assert_eq!(r_weak_owner.0.as_str(), "move_me!");
    assert_eq!(r_weak_owner.1, 43);

    // 2. Arc<(String, u32)>: shared strong and unique strong + live Weak.
    let mut a_shared = black_box(Arc::new((String::from("beta"), 30u32)));
    let a_other = Arc::clone(&a_shared);
    {
        let am = Arc::make_mut(&mut a_shared);
        am.0.push_str("_edit");
        am.1 += 3;
    }
    assert_eq!(a_other.0.as_str(), "beta");
    assert_eq!(a_other.1, 30);
    assert_eq!(a_shared.0.as_str(), "beta_edit");
    assert_eq!(a_shared.1, 33);

    let mut a_weak_owner = black_box(Arc::new((String::from("arc_move"), 99u32)));
    let a_weak = Arc::downgrade(&a_weak_owner);
    assert!(a_weak.upgrade().is_some());
    {
        let am2 = Arc::make_mut(&mut a_weak_owner);
        am2.0.push('?');
        am2.1 += 1;
    }
    assert!(a_weak.upgrade().is_none());
    assert_eq!(a_weak_owner.0.as_str(), "arc_move?");
    assert_eq!(a_weak_owner.1, 100);

    // 3. Direct scalar (u32), byte (u8), and ZST (()) with live Weak.
    let mut r_u32 = black_box(Rc::new(123u32));
    let w_u32 = Rc::downgrade(&r_u32);
    *Rc::make_mut(&mut r_u32) += 7;
    assert!(w_u32.upgrade().is_none());
    assert_eq!(*r_u32, 130);

    let mut r_u8 = black_box(Rc::new(7u8));
    let w_u8 = Rc::downgrade(&r_u8);
    *Rc::make_mut(&mut r_u8) += 2;
    assert!(w_u8.upgrade().is_none());
    assert_eq!(*r_u8, 9);

    let mut r_zst = black_box(Rc::new(()));
    let w_zst = Rc::downgrade(&r_zst);
    *Rc::make_mut(&mut r_zst) = ();
    assert!(w_zst.upgrade().is_none());

    let mut a_u32 = black_box(Arc::new(500u32));
    let aw_u32 = Arc::downgrade(&a_u32);
    *Arc::make_mut(&mut a_u32) += 5;
    assert!(aw_u32.upgrade().is_none());
    assert_eq!(*a_u32, 505);

    // 4. Unsized slices Rc<[u32]> and Arc<[u32]> with shared strong and live Weak.
    let mut r_slice: Rc<[u32]> = black_box(Rc::from([1u32, 2, 3].as_slice()));
    let r_slice_other = Rc::clone(&r_slice);
    Rc::make_mut(&mut r_slice)[1] = 20;
    assert_eq!(&*r_slice_other, &[1, 2, 3]);
    assert_eq!(&*r_slice, &[1, 20, 3]);
    let w_slice = Rc::downgrade(&r_slice);
    Rc::make_mut(&mut r_slice)[2] = 30;
    assert!(w_slice.upgrade().is_none());
    assert_eq!(&*r_slice, &[1, 20, 30]);

    let mut a_slice: Arc<[u32]> = black_box(Arc::from([4u32, 5, 6].as_slice()));
    let aw_slice = Arc::downgrade(&a_slice);
    Arc::make_mut(&mut a_slice)[0] = 40;
    assert!(aw_slice.upgrade().is_none());
    assert_eq!(&*a_slice, &[40, 5, 6]);

    print_u32(493);
}
