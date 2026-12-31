// repr(release-speed): /rc_counted=[1-9]\d*/
// repr(release-speed): rc_declined=0

use std::hint::black_box;
use std::rc::Rc;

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
    let before = (a.val, b.val, Rc::strong_count(&a), Rc::ptr_eq(&a, &b));

    // Shared Rc::make_mut detaches `a` via Clone without disturbing `b`.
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
        Rc::strong_count(&a),
    );

    // Unique Rc::make_mut mutates in place; get_mut succeeds on unique Rc.
    Rc::make_mut(&mut a).val += 7;
    if let Some(m) = Rc::get_mut(&mut a) {
        m.tag += 4;
    }
    let after_a = (a.tag, a.val, Rc::strong_count(&a));
    let unwrapped = Rc::try_unwrap(b).ok().map(|x| (x.tag, x.val));
    println!("{before:?} {mid:?} {after_a:?} {unwrapped:?}");
}
