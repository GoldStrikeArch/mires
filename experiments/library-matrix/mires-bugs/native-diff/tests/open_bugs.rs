//! Tests that pass natively and fail through Mires. Move a test to its feature's file once fixed.
use mires_native_diff::byte_key;
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hint::black_box as bb;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

const HUGE: usize = usize::MAX;

struct CountDrop(Rc<Cell<u32>>);

impl Drop for CountDrop {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

/// Runs `f`, which must panic, and checks that the panic is caught and a live local is dropped.
fn unwinds<T>(f: impl FnOnce() -> T) {
    std::panic::set_hook(Box::new(|_| {}));
    let drops = Rc::new(Cell::new(0));
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _guard = CountDrop(drops.clone());
        bb(f());
    }));
    assert!(result.is_err());
    assert_eq!(drops.get(), 1);
}

// "capacity overflow" aborts in release profiles, so it skips destructors and `catch_unwind`.
// Regressed in 12203e40.
macro_rules! capacity_overflow {
    ($($name:ident: $body:expr;)*) => {$(
        #[test]
        #[ignore = "open bug: capacity overflow aborts"]
        fn $name() {
            unwinds(|| $body);
        }
    )*};
}

struct EndlessHint;

impl Iterator for EndlessHint {
    type Item = Rc<u8>;
    fn next(&mut self) -> Option<Rc<u8>> {
        Some(Rc::new(1))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (HUGE, None)
    }
}

capacity_overflow! {
    vec_rc_with_capacity: Vec::<Rc<u8>>::with_capacity(bb(HUGE));
    vec_string_with_capacity: Vec::<String>::with_capacity(bb(HUGE));
    vec_rc_reserve_exact: { let mut v = vec![Rc::new(1)]; v.reserve_exact(HUGE); v.push(Rc::new(2)); v };
    vec_box_reserve: { let mut v = vec![Box::new(1u64)]; v.reserve(bb(HUGE)); v };
    vec_option_resize: { let mut v: Vec<Option<Rc<u32>>> = vec![]; v.resize(bb(HUGE), None); v };
    vec_option_from_elem: vec![None::<Rc<u8>>; bb(HUGE)];
    vec_u64_resize: { let mut v = vec![1u64]; v.resize(bb(HUGE), 0); v };
    vec_rc_collect: EndlessHint.collect::<Vec<_>>();
}

// The same abort. These already failed before 12203e40.
capacity_overflow! {
    vec_tuple_with_capacity: Vec::<(f64, f64)>::with_capacity(bb(HUGE));
    vec_tuple_reserve: { let mut v = vec![(1.0, 2.0)]; v.reserve(bb(HUGE)); v };
    map_with_capacity: HashMap::<u32, u32>::with_capacity(bb(HUGE)).len();
    map_reserve: { let mut m = HashMap::<String, u32>::new(); m.reserve(bb(HUGE)); m.len() };
    set_with_capacity: HashSet::<u64>::with_capacity(bb(HUGE)).len();
}

#[test]
#[ignore = "open bug: BTreeMap with byte-array keys crashes in release profiles"]
fn byte_array_btree_key() {
    let mut map = BTreeMap::new();
    for i in 0..bb(60u32) {
        map.insert(byte_key(i), i);
    }
    assert_eq!(map.len(), 50);
    assert_eq!(map.get(&byte_key(3)), Some(&53));
}

#[test]
#[ignore = "open bug: sorting byte arrays duplicates and loses elements in dev"]
fn byte_array_sort() {
    let mut keys: Vec<[u8; 4]> = (0..bb(60)).map(byte_key).collect();
    keys.sort();
    // A sorted sequence can still be missing some keys and duplicating others.
    assert_eq!(keys.len(), 60);
    for i in 0..50 {
        let count = keys.iter().filter(|&&key| key == byte_key(i)).count();
        assert_eq!(count, if i < 10 { 2 } else { 1 }, "wrong count for key {i}");
    }
    assert!(keys.windows(2).all(|pair| pair[0] <= pair[1]), "{keys:?}");
}

#[repr(C)]
struct Inner {
    a: u32,
    b: u32,
}

#[repr(C)]
struct Outer {
    inner: Inner,
    c: u32,
}

const _: () = assert!(std::mem::offset_of!(Outer, inner.a) == 0);

#[test]
#[ignore = "open bug: a struct and its first field compare as different addresses"]
fn first_field_address() {
    let outer = Outer {
        inner: Inner { a: 1, b: 2 },
        c: 3,
    };
    let outer = bb(&outer);
    assert_eq!(outer.inner.a + outer.inner.b + outer.c, 6);
    assert!(std::ptr::addr_eq(
        outer as *const Outer,
        &outer.inner.a as *const u32
    ));
}
