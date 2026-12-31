//! Comparisons against native Rust for compiler regressions.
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

macro_rules! capacity_overflow {
    ($($name:ident: $body:expr;)*) => {$(
        #[test]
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
    vec_tuple_with_capacity: Vec::<(f64, f64)>::with_capacity(bb(HUGE));
    vec_tuple_reserve: { let mut v = vec![(1.0, 2.0)]; v.reserve(bb(HUGE)); v };
    vec_zst_push: { let mut v = vec![(); bb(HUGE)]; v.push(()); v };
    map_with_capacity: HashMap::<u32, u32>::with_capacity(bb(HUGE)).len();
    map_reserve: { let mut m = HashMap::<String, u32>::new(); m.reserve(bb(HUGE)); m.len() };
    map_u64_reserve: { let mut m = HashMap::from([(5u64, 8u64)]); m.reserve(bb(HUGE)); m.len() };
    set_with_capacity: HashSet::<u64>::with_capacity(bb(HUGE)).len();
    set_reserve: { let mut s = HashSet::<u32>::new(); s.reserve(bb(HUGE)); s.len() };
}

#[test]
fn fallible_reserve_preserves_contents() {
    let mut values = vec![Some(Rc::new(3u32))];
    assert!(values.try_reserve(bb(HUGE)).is_err());
    assert!(values.try_reserve_exact(bb(HUGE)).is_err());
    assert_eq!(values.len(), 1);
    assert_eq!(values[0].as_deref(), Some(&3));
}

#[test]
fn resize_overflow_drops_fill_value() {
    let fill = Rc::new(3u32);
    let mut values = vec![None];
    unwinds(|| values.resize(bb(HUGE), Some(fill.clone())));
    assert_eq!(Rc::strong_count(&fill), 1);
    assert_eq!(values, [None]);
}

#[test]
fn byte_array_btree_key() {
    let mut map = BTreeMap::new();
    for i in 0..bb(60u32) {
        map.insert(byte_key(i), i);
    }
    assert_eq!(map.len(), 50);
    for i in 0..50 {
        let expected = if i < 10 { i + 50 } else { i };
        assert_eq!(map.get(&byte_key(i)), Some(&expected));
    }
}

#[test]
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

#[test]
fn sort_subslice_of_chunks() {
    for n in [2, 3, 16, 17, 35] {
        let mut data = vec![255u8; (n + 2) * 2];
        let (chunks, _) = data.as_chunks_mut::<2>();
        for (i, row) in chunks[1..=n].iter_mut().enumerate() {
            *row = [((n - i) % 5) as u8, i as u8];
        }
        chunks[1..=n].sort_by_key(|row| row[0]);
        let mut pos = 2;
        for k in 0..5 {
            for i in 0..n {
                if (n - i) % 5 == k {
                    assert_eq!((data[pos], data[pos + 1]), (k as u8, i as u8));
                    pos += 2;
                }
            }
        }
        assert_eq!(&data[..2], &[255, 255]);
        assert_eq!(&data[pos..], &[255, 255]);
    }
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
    let parent = outer as *const Outer;
    let inner = &outer.inner as *const Inner;
    assert!(std::ptr::addr_eq(parent, inner));
    assert!(std::ptr::addr_eq(inner, &outer.inner.a));
    assert!(!std::ptr::addr_eq(parent, &outer.inner.b));
    assert!(!std::ptr::addr_eq(parent, &outer.c));

    let pair = bb(Inner { a: 1, b: 2 });
    assert!(std::ptr::addr_eq(&pair, &pair.a));
    assert!(!std::ptr::addr_eq(&pair, &pair.b));
    assert!(!std::ptr::addr_eq(parent, &pair));
}

#[test]
fn btreemap_unit_key_ops() {
    let mut m: HashMap<(), i64> = HashMap::new();
    let mut b: BTreeMap<(), i64> = BTreeMap::new();
    for i in 0..200i64 {
        match i % 6 {
            0 | 1 => assert_eq!(m.insert(bb(()), i), b.insert(bb(()), i)),
            2 => assert_eq!(m.remove(&()), b.remove(&())),
            3 => {
                *m.entry(bb(())).or_insert(7) += 3;
                *b.entry(bb(())).or_insert(7) += 3;
            }
            4 => {
                m.entry(bb(()))
                    .and_modify(|v| *v ^= 0x5_0000_0001)
                    .or_insert_with(|| -5);
                b.entry(bb(()))
                    .and_modify(|v| *v ^= 0x5_0000_0001)
                    .or_insert_with(|| -5);
            }
            _ => {
                m.retain(|_, v| *v % 3 != 0);
                b.retain(|_, v| *v % 3 != 0);
            }
        }
        assert_eq!(m.len(), b.len());
        assert_eq!(m.get(&()), b.get(&()));
    }
    println!("{:?}", b.into_iter().collect::<Vec<_>>());
}
