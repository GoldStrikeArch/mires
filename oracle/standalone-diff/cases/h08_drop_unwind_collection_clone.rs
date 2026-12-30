// panic: unwind

use std::cell::RefCell;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static DROPS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct Bomb {
    id: u32,
    explode_on_clone: bool,
}

impl Clone for Bomb {
    fn clone(&self) -> Self {
        if self.explode_on_clone {
            panic!("clone boom {}", self.id);
        }
        Bomb {
            id: self.id + 100,
            explode_on_clone: false,
        }
    }
}

impl Drop for Bomb {
    fn drop(&mut self) {
        DROPS.with(|d| d.borrow_mut().push(self.id));
    }
}

pub fn show() {
    DROPS.with(|d| d.borrow_mut().clear());

    let src = vec![
        Bomb {
            id: black_box(1),
            explode_on_clone: false,
        },
        Bomb {
            id: black_box(2),
            explode_on_clone: false,
        },
        Bomb {
            id: black_box(3),
            explode_on_clone: true,
        },
        Bomb {
            id: black_box(4),
            explode_on_clone: false,
        },
    ];

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _cloned = src.clone();
    }))
    .is_err();

    let after_unwind = DROPS.with(|d| d.borrow().clone());
    let src_len = src.len();
    drop(src);
    let after_drop = DROPS.with(|d| d.borrow().clone());

    println!("{panicked} {src_len} {after_unwind:?} {after_drop:?}");
}
