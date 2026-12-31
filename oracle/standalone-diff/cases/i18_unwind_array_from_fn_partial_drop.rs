// panic: unwind

use std::cell::RefCell;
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
    LOG.with(|l| l.borrow_mut().clear());

    // 1. array::from_fn panic at index 3 -> initialized prefix 0..3 dropped, 3..6 never dropped.
    let arr_err = catch_unwind(AssertUnwindSafe(|| {
        let _a: [Guard; 6] = std::array::from_fn(|idx| {
            if idx == black_box(3) {
                panic!("array from_fn boom {idx}");
            }
            Guard(10 + idx as u32)
        });
    }))
    .is_err();
    let after_arr = LOG.with(|l| l.borrow().clone());

    // 2. Vec::from_iter panic mid-stream -> collected prefix dropped.
    let iter_err = catch_unwind(AssertUnwindSafe(|| {
        let _v: Vec<Guard> = (0..6u32)
            .map(|i| {
                if i == black_box(4) {
                    panic!("from_iter boom {i}");
                }
                Guard(100 + i)
            })
            .collect();
    }))
    .is_err();
    let after_iter = LOG.with(|l| l.borrow().clone());

    // 3. Vec::extend panic preserves original + newly pushed elements cleanly.
    let mut existing = vec![Guard(200), Guard(201)];
    let ext_err = catch_unwind(AssertUnwindSafe(|| {
        existing.extend((0..5u32).map(|i| {
            if i == black_box(2) {
                panic!("extend boom {i}");
            }
            Guard(210 + i)
        }));
    }))
    .is_err();
    let after_ext = LOG.with(|l| l.borrow().clone());
    let surviving_len = existing.len();
    drop(existing);
    let final_log = LOG.with(|l| l.borrow().clone());

    println!(
        "{arr_err} {after_arr:?} | {iter_err} {after_iter:?} | {ext_err} {after_ext:?} {surviving_len} {final_log:?}"
    );
}
