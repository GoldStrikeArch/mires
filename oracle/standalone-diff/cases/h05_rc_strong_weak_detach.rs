// repr(release-speed): /rc_counted=[1-9]\d*/
use std::cell::RefCell;
use std::hint::black_box;
use std::rc::Rc;

thread_local! {
    static EVENTS: RefCell<Vec<(char, u32)>> = const { RefCell::new(Vec::new()) };
}

fn log(kind: char, val: u32) {
    EVENTS.with(|e| e.borrow_mut().push((kind, val)));
}

struct Tracked(u32);

impl Clone for Tracked {
    fn clone(&self) -> Self {
        log('C', self.0);
        Tracked(self.0)
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        log('D', self.0);
    }
}

pub fn show() {
    EVENTS.with(|e| e.borrow_mut().clear());

    let r1 = Rc::new(Tracked(black_box(10)));
    let weak = Rc::downgrade(&r1);
    let mut r2 = Rc::clone(&r1);

    // make_mut clones and detaches r2 while r1 + weak keep original allocation (10).
    Rc::make_mut(&mut r2).0 = 11;
    let s1 = (r1.0, r2.0, Rc::strong_count(&r1), Rc::strong_count(&r2));
    let up_before = weak.upgrade().map(|u| u.0);

    // Dropping r1 leaves weak-only allocation; Tracked(10) drops immediately.
    drop(r1);
    let up_after_drop = weak.upgrade().is_none();

    // r2 is now uniquely owned: make_mut mutates in place without cloning.
    Rc::make_mut(&mut r2).0 = 12;
    let r2_final = r2.0;
    drop(r2);
    drop(weak);

    let trace = EVENTS.with(|e| {
        e.borrow()
            .iter()
            .map(|(k, v)| format!("{k}{v}"))
            .collect::<Vec<_>>()
            .join(",")
    });
    println!(
        "{} {} {} {} {:?} {up_after_drop} {r2_final} {trace}",
        s1.0, s1.1, s1.2, s1.3, up_before
    );
}
