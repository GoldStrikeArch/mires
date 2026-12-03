//! Regression for `slab::key_of_zst`:
//! Taking `&` or `&raw` of a zero-sized field inside a non-ZST container (such as
//! `Entry::Occupied(())` inside `Vec<Entry<()>>`, whether represented as `NullNiche`,
//! `SentinelNiche`, `TaggedObject`, or a struct field) must preserve the enclosing
//! container's byte-offset address so `Slab::key_of` and `ptr::eq` distinguish slots.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::vec::Vec;
use core::hint::black_box;
use core::num::NonZeroUsize;

#[derive(Clone, Copy)]
enum Entry<T> {
    Vacant(usize),
    Occupied(T),
}

struct MiniSlab<T> {
    entries: Vec<Entry<T>>,
    next: usize,
}

impl<T> MiniSlab<T> {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            next: 0,
        }
    }

    fn insert(&mut self, val: T) -> usize {
        let key = self.next;
        if key == self.entries.len() {
            self.entries.push(Entry::Occupied(val));
            self.next = key + 1;
        } else {
            let prev = core::mem::replace(&mut self.entries[key], Entry::Occupied(val));
            match prev {
                Entry::Vacant(next) => self.next = next,
                Entry::Occupied(_) => panic!("expected vacant"),
            }
        }
        key
    }

    fn remove(&mut self, key: usize) -> T {
        let prev = core::mem::replace(&mut self.entries[key], Entry::Vacant(self.next));
        match prev {
            Entry::Occupied(val) => {
                self.next = key;
                val
            }
            Entry::Vacant(_) => panic!("expected occupied"),
        }
    }

    #[inline(never)]
    fn get(&self, key: usize) -> Option<&T> {
        match self.entries.get(key) {
            Some(Entry::Occupied(val)) => Some(val),
            _ => None,
        }
    }

    #[inline(never)]
    fn get_mut(&mut self, key: usize) -> Option<&mut T> {
        match self.entries.get_mut(key) {
            Some(Entry::Occupied(val)) => Some(val),
            _ => None,
        }
    }

    #[inline(never)]
    fn idx(&self, key: usize) -> &T {
        match &self.entries[key] {
            Entry::Occupied(val) => val,
            _ => panic!("invalid key"),
        }
    }

    #[inline(never)]
    fn key_of(&self, present_element: &T) -> usize {
        let element_ptr = present_element as *const T as usize;
        let base_ptr = self.entries.as_ptr() as usize;
        let byte_offset = element_ptr.checked_sub(base_ptr).expect("oob");
        byte_offset / core::mem::size_of::<Entry<T>>()
    }
}

#[derive(Clone, Copy)]
struct ZstWrapper;

enum ThreeWay {
    Empty,
    Tag(ZstWrapper),
    Data(u32, u32),
}

struct WithTailZst {
    head: u32,
    tail: (),
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    // 1. Slab<()> across initial inserts, removal/reuse, and Vec reallocation growth.
    let mut slab: MiniSlab<()> = MiniSlab::new();
    let k0 = slab.insert(());
    let k1 = slab.insert(());
    let k2 = slab.insert(());
    assert_eq!(k0, 0);
    assert_eq!(k1, 1);
    assert_eq!(k2, 2);

    assert_eq!(slab.key_of(slab.idx(k0)), 0);
    assert_eq!(slab.key_of(slab.idx(k1)), 1);
    assert_eq!(slab.key_of(slab.idx(k2)), 2);
    assert_eq!(slab.key_of(slab.get(k0).unwrap()), 0);
    assert_eq!(slab.key_of(slab.get(k1).unwrap()), 1);
    assert_eq!(slab.key_of(slab.get(k2).unwrap()), 2);

    assert!(core::ptr::eq(slab.idx(k1), slab.get(k1).unwrap()));
    assert!(!core::ptr::eq(slab.idx(k0), slab.idx(k1)));

    // Remove middle slot, reuse it, and force several Vec growths.
    slab.remove(k1);
    assert!(slab.get(k1).is_none());
    let reused = slab.insert(());
    assert_eq!(reused, 1);
    for expected in 3..20usize {
        assert_eq!(slab.insert(()), expected);
    }
    for k in [0usize, 1, 2, 7, 15, 19] {
        let r_idx = black_box(slab.idx(k));
        let r_get = black_box(slab.get(k).unwrap());
        assert_eq!(slab.key_of(r_idx), k);
        assert_eq!(slab.key_of(r_get), k);
        assert!(core::ptr::eq(r_idx, r_get));
        let ptr_mut: *const () = slab.get_mut(k).unwrap();
        let off = (ptr_mut as usize)
            .checked_sub(slab.entries.as_ptr() as usize)
            .expect("mut oob");
        assert_eq!(off / core::mem::size_of::<Entry<()>>(), k);
    }

    // 2. Result<(), NonZeroUsize> (NullNiche with non-null payload).
    let mut results: Vec<Result<(), NonZeroUsize>> = Vec::new();
    results.push(Ok(()));
    results.push(Err(NonZeroUsize::new(9).unwrap()));
    results.push(Ok(()));
    let base_res = results.as_ptr() as usize;
    for idx in [0usize, 2] {
        let unit_ref = match results.get(idx) {
            Some(Ok(u)) => u,
            _ => panic!("expected Ok"),
        };
        let off = (unit_ref as *const () as usize)
            .checked_sub(base_res)
            .expect("res oob");
        assert_eq!(off / core::mem::size_of::<Result<(), NonZeroUsize>>(), idx);
    }

    // 3. Multi-variant TaggedObject enum holding a ZST variant in a Vec.
    let mut three: Vec<ThreeWay> = Vec::new();
    three.push(ThreeWay::Empty);
    three.push(ThreeWay::Tag(ZstWrapper));
    three.push(ThreeWay::Data(1, 2));
    three.push(ThreeWay::Tag(ZstWrapper));
    let base_three = three.as_ptr() as usize;
    for idx in [1usize, 3] {
        let z_ref = match three.get(idx) {
            Some(ThreeWay::Tag(z)) => z,
            _ => panic!("expected Tag"),
        };
        let off = (z_ref as *const ZstWrapper as usize)
            .checked_sub(base_three)
            .expect("three oob");
        assert_eq!(off / core::mem::size_of::<ThreeWay>(), idx);
    }

    // 4. Struct with a non-zero-offset ZST field preserves exact field byte offset.
    let mut structs: Vec<WithTailZst> = Vec::new();
    structs.push(WithTailZst { head: 10, tail: () });
    structs.push(WithTailZst { head: 20, tail: () });
    let s1 = &structs[1];
    let p_struct = s1 as *const WithTailZst as usize;
    let p_tail = &s1.tail as *const () as usize;
    assert_eq!(p_tail - p_struct, core::mem::offset_of!(WithTailZst, tail));
    assert_eq!(s1.head, 20);

    print_u32(492);
}
