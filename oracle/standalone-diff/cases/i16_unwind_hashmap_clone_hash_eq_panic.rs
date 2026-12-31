// panic: unwind

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
struct ConstHasher(u64);
impl Hasher for ConstHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(31).wrapping_add(b as u64);
        }
    }
}

struct CloneBomb {
    id: u32,
    boom: bool,
}

impl Clone for CloneBomb {
    fn clone(&self) -> Self {
        if self.boom {
            panic!("hashmap clone boom {}", self.id);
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

struct PanicKey {
    val: u32,
    boom_hash: bool,
    boom_eq: bool,
}

impl Hash for PanicKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.boom_hash {
            panic!("hashmap hash boom");
        }
        // Force collision within bucket 1.
        1u32.hash(state);
    }
}

impl PartialEq for PanicKey {
    fn eq(&self, other: &Self) -> bool {
        if self.boom_eq || other.boom_eq {
            panic!("hashmap eq boom");
        }
        self.val == other.val
    }
}

impl Eq for PanicKey {}

struct Guard(u32);
impl Drop for Guard {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.0));
    }
}

pub fn show() {
    // 1. HashMap::clone panic midway through entries (deterministic custom hasher + sorted drop check).
    LOG.with(|l| l.borrow_mut().clear());
    let mut m: HashMap<u32, CloneBomb, BuildHasherDefault<ConstHasher>> = HashMap::default();
    for i in 1..=6u32 {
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
    let cloned_drops = LOG.with(|l| l.borrow().len());
    let cloned_all_above_100 = LOG.with(|l| l.borrow().iter().all(|&id| id > 100));
    let orig_len = m.len();
    drop(m);
    let mut orig_ids: Vec<u32> =
        LOG.with(|l| l.borrow().iter().copied().filter(|&id| id < 100).collect());
    orig_ids.sort();

    // 2. HashMap Hash::hash & Eq::eq panics during insert/entry/get.
    LOG.with(|l| l.borrow_mut().clear());
    let mut pm: HashMap<PanicKey, Guard, BuildHasherDefault<ConstHasher>> = HashMap::default();
    pm.insert(
        PanicKey {
            val: 1,
            boom_hash: false,
            boom_eq: false,
        },
        Guard(10),
    );
    pm.insert(
        PanicKey {
            val: 2,
            boom_hash: false,
            boom_eq: false,
        },
        Guard(20),
    );

    let hash_panicked = catch_unwind(AssertUnwindSafe(|| {
        pm.insert(
            PanicKey {
                val: 3,
                boom_hash: black_box(true),
                boom_eq: false,
            },
            Guard(300),
        );
    }))
    .is_err();
    let eq_panicked = catch_unwind(AssertUnwindSafe(|| {
        pm.insert(
            PanicKey {
                val: 4,
                boom_hash: false,
                boom_eq: black_box(true),
            },
            Guard(400),
        );
    }))
    .is_err();
    let after_key_panics = LOG.with(|l| l.borrow().clone());
    let mut surviving: Vec<u32> = pm.keys().map(|k| k.val).collect();
    surviving.sort();
    drop(pm);
    let mut final_drops = LOG.with(|l| l.borrow().clone());
    final_drops.sort();

    println!(
        "{clone_panicked} {} {cloned_all_above_100} {orig_len} {orig_ids:?} | {hash_panicked} {eq_panicked} {after_key_panics:?} {surviving:?} {final_drops:?}",
        cloned_drops <= 5
    );
}
