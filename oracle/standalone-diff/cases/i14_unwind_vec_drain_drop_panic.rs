// panic: unwind

use std::cell::RefCell;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct Bomb {
    id: u32,
    explode: bool,
}

impl Drop for Bomb {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.id));
        if self.explode {
            self.explode = false;
            panic!("drain drop boom {}", self.id);
        }
    }
}

pub fn show() {
    LOG.with(|l| l.borrow_mut().clear());

    let mut v = vec![
        Bomb {
            id: 10,
            explode: false,
        },
        Bomb {
            id: 20,
            explode: false,
        },
        Bomb {
            id: 30,
            explode: black_box(true),
        },
        Bomb {
            id: 40,
            explode: false,
        },
        Bomb {
            id: 50,
            explode: false,
        },
        Bomb {
            id: 60,
            explode: false,
        },
    ];

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let mut d = v.drain(1..5);
        let first = d.next().unwrap();
        drop(first);
        // Dropping `d` drops remaining drained elements (30 explodes, 40 still cleaned up,
        // and tail 60 backshifts to index 1).
        drop(d);
    }))
    .is_err();

    let during_drain = LOG.with(|l| l.borrow().clone());
    let remaining_ids: Vec<u32> = v.iter().map(|b| b.id).collect();
    drop(v);
    let final_log = LOG.with(|l| l.borrow().clone());

    println!("{panicked} {during_drain:?} {remaining_ids:?} {final_log:?}");
}
