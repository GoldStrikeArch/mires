// panic: unwind

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct CloneBomb {
    id: u32,
    boom: bool,
}

impl Clone for CloneBomb {
    fn clone(&self) -> Self {
        if self.boom {
            panic!("btree clone boom {}", self.id);
        }
        CloneBomb {
            id: self.id + 100,
            boom: false,
        }
    }
}

impl Drop for CloneBomb {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.id));
    }
}

#[derive(Eq, PartialEq)]
struct OrdKey {
    val: u32,
    boom: bool,
}

impl Ord for OrdKey {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.boom || other.boom {
            panic!("btree ord boom");
        }
        self.val.cmp(&other.val)
    }
}

impl PartialOrd for OrdKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Guard(u32);
impl Drop for Guard {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.0));
    }
}

pub fn show() {
    LOG.with(|l| l.borrow_mut().clear());

    // 1. BTreeMap::clone panic midway through entries.
    let mut m = BTreeMap::new();
    for i in 1..=5u32 {
        m.insert(
            i,
            CloneBomb {
                id: i,
                boom: black_box(i == 4),
            },
        );
    }
    let clone_panicked = catch_unwind(AssertUnwindSafe(|| {
        let _c = m.clone();
    }))
    .is_err();
    let after_clone = LOG.with(|l| l.borrow().clone());
    let orig_len = m.len();
    drop(m);
    let after_orig = LOG.with(|l| l.borrow().clone());

    // 2. BTreeMap custom Ord panic during insert/get/remove.
    LOG.with(|l| l.borrow_mut().clear());
    let mut om: BTreeMap<OrdKey, Guard> = BTreeMap::new();
    for i in [10u32, 20, 30] {
        om.insert(
            OrdKey {
                val: i,
                boom: false,
            },
            Guard(i),
        );
    }
    let ins_panicked = catch_unwind(AssertUnwindSafe(|| {
        om.insert(
            OrdKey {
                val: 25,
                boom: black_box(true),
            },
            Guard(999),
        );
    }))
    .is_err();
    let get_panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = om.get(&OrdKey {
            val: 20,
            boom: black_box(true),
        });
    }))
    .is_err();
    let rem_panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = om.remove(&OrdKey {
            val: 20,
            boom: black_box(true),
        });
    }))
    .is_err();
    let after_ord_ops = LOG.with(|l| l.borrow().clone());
    let surviving: Vec<u32> = om.keys().map(|k| k.val).collect();
    drop(om);
    let final_ord = LOG.with(|l| l.borrow().clone());

    println!(
        "{clone_panicked} {orig_len} {after_clone:?} {after_orig:?} | {ins_panicked} {get_panicked} {rem_panicked} {after_ord_ops:?} {surviving:?} {final_ord:?}"
    );
}
