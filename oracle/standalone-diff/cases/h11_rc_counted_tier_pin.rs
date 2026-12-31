// repr(release-speed): /rc_counted=[1-9]\d*/
use std::hint::black_box;
use std::rc::Rc;

struct Counter {
    id: u32,
    val: u32,
}

pub fn show() {
    let r1 = Rc::new(Counter {
        id: black_box(7),
        val: black_box(10),
    });
    let r2 = Rc::clone(&r1);
    let c2 = Rc::strong_count(&r1);
    let sum = r1.id + r2.val;
    drop(r2);
    let c1 = Rc::strong_count(&r1);
    let unwrapped = Rc::try_unwrap(r1).ok().map(|c| c.id * 10 + c.val);
    println!("{c2} {sum} {c1} {unwrapped:?}");
}
