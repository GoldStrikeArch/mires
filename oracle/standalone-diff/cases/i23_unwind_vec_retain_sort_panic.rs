// panic: unwind

use std::cell::RefCell;
use std::cmp::Ordering;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct Guard(u32);
impl Drop for Guard {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.0));
    }
}

pub fn show() {
    // 1. Vec::retain predicate panic drops removed prefix and preserves remaining elements.
    LOG.with(|l| l.borrow_mut().clear());
    let mut v = vec![Guard(1), Guard(2), Guard(3), Guard(4), Guard(5)];
    let retain_err = catch_unwind(AssertUnwindSafe(|| {
        v.retain(|g| {
            if g.0 == black_box(4) {
                panic!("retain boom");
            }
            g.0 % 2 == 1
        });
    }))
    .is_err();
    let after_retain = LOG.with(|l| l.borrow().clone());
    let remaining: Vec<u32> = v.iter().map(|g| g.0).collect();
    drop(v);
    let mut all_retain_drops = LOG.with(|l| l.borrow().clone());
    all_retain_drops.sort();

    // 2. slice::sort_by comparator panic leaves all elements initialized (no double-drop or leak!).
    LOG.with(|l| l.borrow_mut().clear());
    let mut s = vec![Guard(30), Guard(10), Guard(40), Guard(20), Guard(50)];
    let mut cmp_calls = 0u32;
    let sort_err = catch_unwind(AssertUnwindSafe(|| {
        s.sort_by(|a, b| {
            cmp_calls += 1;
            if cmp_calls == black_box(3) {
                panic!("sort_by boom");
            }
            a.0.cmp(&b.0)
        });
    }))
    .is_err();
    let len_after_sort = s.len();
    drop(s);
    let mut sort_drops = LOG.with(|l| l.borrow().clone());
    sort_drops.sort();

    println!(
        "{retain_err} {after_retain:?} {remaining:?} {all_retain_drops:?} | {sort_err} {len_after_sort} {sort_drops:?}"
    );
}
