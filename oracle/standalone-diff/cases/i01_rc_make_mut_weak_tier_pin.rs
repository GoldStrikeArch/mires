// repr(release-speed): /rc_declined=[1-9]\d*/
// repr(release-speed): rc_counted=0

use std::hint::black_box;
use std::rc::{Rc, Weak};

#[derive(Clone)]
struct Item {
    tag: u32,
    val: u32,
}

pub fn show() {
    let mut a = Rc::new(Item {
        tag: black_box(3),
        val: black_box(10),
    });
    let b = Rc::clone(&a);
    let w: Weak<Item> = Rc::downgrade(&a);
    let before = (a.val, b.val, Rc::strong_count(&a), Rc::weak_count(&a));

    // Rc::make_mut must detach `a` without disturbing `b` or `w`.
    {
        let m = Rc::make_mut(&mut a);
        m.val += 25;
        m.tag ^= 1;
    }
    let mid = (
        a.tag,
        a.val,
        b.tag,
        b.val,
        Rc::ptr_eq(&a, &b),
        w.upgrade().map(|u| u.val),
    );

    // Now `a` is unique; a second make_mut mutates in place.
    Rc::make_mut(&mut a).val += 7;
    let after_a = (a.tag, a.val, Rc::strong_count(&a));
    drop(b);
    let weak_dead = w.upgrade().is_none();
    println!("{before:?} {mid:?} {after_a:?} {weak_dead}");
}
