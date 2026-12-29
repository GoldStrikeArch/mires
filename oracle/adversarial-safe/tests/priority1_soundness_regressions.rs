#![forbid(unsafe_code)]
#![allow(
    non_camel_case_types,
    non_snake_case,
    dead_code,
    confusable_idents,
    mixed_script_confusables
)]

//! End-to-end `#![forbid(unsafe_code)]` regression suite pinning every Priority 1
//! fail-open and silent-miscompilation fix across `dev`, `release-size`, and
//! `release-speed` on Node (V8), Bun (JSC), and Deno (V8).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt;
use std::hint::black_box;
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, LazyLock, Once, OnceLock};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReprCFields {
    a: u32,
    b: u32,
    c: u64,
    d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NestedOuter {
    head: u32,
    inner: ReprCFields,
    tail: u32,
}

#[test]
fn repr_c_field_addresses_and_nested_offsets_match_layout() {
    let s = black_box(ReprCFields {
        a: 1,
        b: 2,
        c: 3,
        d: 4,
    });
    let base = (&s as *const ReprCFields) as usize;
    let pa = (&s.a as *const u32) as usize;
    let pb = (&s.b as *const u32) as usize;
    let pc = (&s.c as *const u64) as usize;
    let pd = (&s.d as *const u32) as usize;

    assert_eq!(pa.wrapping_sub(base), std::mem::offset_of!(ReprCFields, a));
    assert_eq!(pb.wrapping_sub(base), std::mem::offset_of!(ReprCFields, b));
    assert_eq!(pc.wrapping_sub(base), std::mem::offset_of!(ReprCFields, c));
    assert_eq!(pd.wrapping_sub(base), std::mem::offset_of!(ReprCFields, d));
    assert_ne!(pa, pb);
    assert_ne!(pb, pc);
    assert_ne!(pc, pd);

    let outer = black_box(NestedOuter {
        head: 9,
        inner: s,
        tail: 10,
    });
    let obase = (&outer as *const NestedOuter) as usize;
    let o_inner_c = (&outer.inner.c as *const u64) as usize;
    let o_tail = (&outer.tail as *const u32) as usize;
    assert_eq!(
        o_inner_c.wrapping_sub(obase),
        std::mem::offset_of!(NestedOuter, inner) + std::mem::offset_of!(ReprCFields, c)
    );
    assert_eq!(
        o_tail.wrapping_sub(obase),
        std::mem::offset_of!(NestedOuter, tail)
    );
}

#[test]
fn array_and_vec_element_strides_match_across_profiles() {
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Pair {
        x: u32,
        y: u32,
    }

    let arr = black_box([
        Pair { x: 1, y: 2 },
        Pair { x: 3, y: 4 },
        Pair { x: 5, y: 6 },
    ]);
    let p0 = (&arr[0] as *const Pair) as usize;
    let p1 = (&arr[1] as *const Pair) as usize;
    let p2 = (&arr[2] as *const Pair) as usize;
    assert_eq!(p1.wrapping_sub(p0), std::mem::size_of::<Pair>());
    assert_eq!(p2.wrapping_sub(p1), std::mem::size_of::<Pair>());

    let mat = black_box([[1u32, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]);
    let m0 = (&mat[0] as *const [u32; 3]) as usize;
    let m1 = (&mat[1] as *const [u32; 3]) as usize;
    assert_eq!(m1.wrapping_sub(m0), std::mem::size_of::<[u32; 3]>());

    let vec_arr = black_box(vec![[1u16, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]);
    let v0 = (&vec_arr[0] as *const [u16; 4]) as usize;
    let v1 = (&vec_arr[1] as *const [u16; 4]) as usize;
    let v2 = (&vec_arr[2] as *const [u16; 4]) as usize;
    assert_eq!(v1.wrapping_sub(v0), std::mem::size_of::<[u16; 4]>());
    assert_eq!(v2.wrapping_sub(v1), std::mem::size_of::<[u16; 4]>());
}

#[test]
fn rc_identity_by_route_and_large_alloc_address_reuse() {
    #[derive(Debug)]
    struct Node {
        id: u32,
        tag: String,
    }

    let rc_agg = black_box(Rc::new(Node {
        id: 42,
        tag: String::from("alpha"),
    }));
    let p_typed: *const Node = &*rc_agg;
    let p_u8: *const u8 = p_typed.cast::<u8>();
    let p_unit: *const () = p_typed.cast::<()>();
    assert_eq!(p_typed as usize, p_u8 as usize);
    assert_eq!(p_typed as usize, p_unit as usize);
    assert_eq!(Rc::as_ptr(&rc_agg) as usize, p_typed as usize);

    let rc_prim = black_box(Rc::new(123_456u64));
    let pp: *const u64 = &*rc_prim;
    assert_eq!(pp as usize, pp.cast::<u8>() as usize);
    assert_eq!(Rc::as_ptr(&rc_prim) as usize, pp as usize);

    // Repeated >4KiB alloc + address observation + drop must reuse synthetic address space.
    let mut sum = 0usize;
    for i in 0..600usize {
        let buf = vec![(i & 0xff) as u8; 16 * 1024];
        sum ^= (buf.as_ptr() as usize) & 0xfff;
        black_box(&buf);
    }
    assert_eq!(sum, 0);
}

#[test]
fn vec_inplace_growth_does_not_collide_with_neighbor_allocation() {
    let mut v: Vec<(i32, i32)> = Vec::with_capacity(2);
    v.push((1, 2));
    v.push((3, 4));
    let _initial = black_box(v.as_ptr() as usize);
    let neighbor = black_box(Box::new((99i32, 100i32)));
    let neighbor_addr = (&*neighbor as *const (i32, i32)) as usize;
    for i in 2..64 {
        v.push((i, i * 2));
    }
    for elem in &v {
        let elem_addr = (elem as *const (i32, i32)) as usize;
        assert_ne!(elem_addr, neighbor_addr);
    }
}

#[test]
fn powi_matches_native_bit_exact() {
    let f64_cases: &[(f64, i32, u64)] = &[
        (1.1, 20, 0x401a_e8f5_bf28_c7d5),
        (1.1, -20, 4_594_523_471_392_779_674),
        (0.5, 10, (0.5_f64.powi(10)).to_bits()),
        (-2.5, 7, (-610.351_562_5_f64).to_bits()),
        (1.0, i32::MIN, 1.0_f64.to_bits()),
        (-1.0, i32::MIN, 1.0_f64.to_bits()),
        (2.0, i32::MIN, 0.0_f64.to_bits()),
        (0.5, i32::MIN, f64::INFINITY.to_bits()),
        (0.0, 0, 1.0_f64.to_bits()),
        (-0.0, 3, (-0.0_f64).to_bits()),
        (-0.0, -3, f64::NEG_INFINITY.to_bits()),
        (f64::INFINITY, -1, 0.0_f64.to_bits()),
        (f64::NEG_INFINITY, 3, f64::NEG_INFINITY.to_bits()),
    ];
    for &(x, n, expected_bits) in f64_cases {
        let got = black_box(x).powi(black_box(n));
        assert_eq!(got.to_bits(), expected_bits, "f64 powi({x}, {n})");
    }

    let f32_cases: &[(f32, i32, u32)] = &[
        (1.1, 20, 0x40d7_47b5),
        (-2.5, 7, (-610.351_562_5_f32).to_bits()),
        (1.0, i32::MIN, 1.0_f32.to_bits()),
        (2.0, i32::MIN, 0.0_f32.to_bits()),
        (-0.0, 3, (-0.0_f32).to_bits()),
    ];
    for &(x, n, expected_bits) in f32_cases {
        let got = black_box(x).powi(black_box(n));
        assert_eq!(got.to_bits(), expected_bits, "f32 powi({x}, {n})");
    }
}

#[test]
fn repr_u128_high_discriminants_and_single_variant_repr_u8() {
    #[repr(u128)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BigFieldless {
        Zero = 0,
        Mid = 1u128 << 127,
        Max = u128::MAX,
    }

    #[repr(u128)]
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum BigTagged {
        Zero(u32) = 0,
        Mid(String) = 1u128 << 127,
        Max(u64) = u128::MAX,
    }

    #[repr(u8)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SingleByte {
        Only = 42,
    }

    const C_MAX: BigFieldless = BigFieldless::Max;
    const C_MID: BigFieldless = BigFieldless::Mid;

    assert_eq!(black_box(C_MAX) as u128, u128::MAX);
    assert_eq!(black_box(C_MID) as u128, 1u128 << 127);
    assert_eq!(black_box(BigFieldless::Zero) as u128, 0);
    assert_eq!(
        match black_box(C_MAX) {
            BigFieldless::Zero => 0,
            BigFieldless::Mid => 1,
            BigFieldless::Max => 2,
        },
        2
    );

    let t_max = black_box(BigTagged::Max(77));
    let t_mid = black_box(BigTagged::Mid(String::from("hi")));
    assert_eq!(
        std::mem::discriminant(&t_max),
        std::mem::discriminant(&BigTagged::Max(0))
    );
    assert_ne!(
        std::mem::discriminant(&t_max),
        std::mem::discriminant(&t_mid)
    );
    assert_eq!(black_box(SingleByte::Only) as u8, 42);
}

#[test]
fn colliding_unicode_reserved_and_tag_field_names_stay_distinct() {
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct CollideStruct {
        α: i32,
        β: i32,
        TAG: i32,
        TAG_: i32,
        r#type: i32,
        _type: i32,
        class: i32,
        _class: i32,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum CollideEnum {
        Variant {
            α: i32,
            β: i32,
            TAG: i32,
            TAG_: i32,
            class: i32,
            _class: i32,
        },
        Other(i32),
    }

    let s = black_box(CollideStruct {
        α: 1,
        β: 2,
        TAG: 3,
        TAG_: 4,
        r#type: 5,
        _type: 6,
        class: 7,
        _class: 8,
    });
    assert_eq!(
        (
            s.α, s.β, s.TAG, s.TAG_, s.r#type, s._type, s.class, s._class
        ),
        (1, 2, 3, 4, 5, 6, 7, 8)
    );

    let e = black_box(CollideEnum::Variant {
        α: 11,
        β: 12,
        TAG: 13,
        TAG_: 14,
        class: 15,
        _class: 16,
    });
    match e {
        CollideEnum::Variant {
            α,
            β,
            TAG,
            TAG_,
            class,
            _class,
        } => assert_eq!((α, β, TAG, TAG_, class, _class), (11, 12, 13, 14, 15, 16)),
        CollideEnum::Other(_) => panic!("wrong variant"),
    }
}

#[test]
fn format_display_side_effects_and_panics_not_hoisted_or_reordered() {
    struct CountingDisplay<'a> {
        counter: &'a Cell<u32>,
        panic_at: u32,
    }

    impl fmt::Display for CountingDisplay<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let next = self.counter.get() + 1;
            self.counter.set(next);
            if next == self.panic_at {
                panic!("display boom at {next}");
            }
            write!(f, "n={next}")
        }
    }

    let counter = Cell::new(0);
    let d = CountingDisplay {
        counter: &counter,
        panic_at: 99,
    };
    let mut out = Vec::new();
    for _ in 0..4 {
        out.push(format!("{d}"));
    }
    assert_eq!(counter.get(), 4);
    assert_eq!(out, vec!["n=1", "n=2", "n=3", "n=4"]);

    let counter2 = Cell::new(0);
    let caught = panic::catch_unwind(AssertUnwindSafe(|| {
        let d2 = CountingDisplay {
            counter: &counter2,
            panic_at: 2,
        };
        let mut last = String::new();
        for _ in 0..3 {
            last = format!("{d2}");
        }
        last
    }));
    assert!(caught.is_err());
    assert_eq!(counter2.get(), 2);
}

#[test]
fn set_discriminant_only_helper_invalidates_gvn_and_licm() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mode {
        A,
        B,
        C(u32),
    }

    #[inline(never)]
    fn flip_to_b(m: &mut Mode) {
        *m = Mode::B;
    }

    let mut m = black_box(Mode::C(7));
    let before = matches!(m, Mode::C(_));
    flip_to_b(&mut m);
    let after = matches!(m, Mode::B);
    assert!(before);
    assert!(after);
}

#[test]
fn arena_bounds_checks_survive_merge_pre_push_and_nested_loops() {
    #[inline(never)]
    fn merge_return_vec(cond: bool, other: bool) -> Vec<u8> {
        if cond {
            if other {
                return vec![1; 20];
            }
        }
        vec![2; 10]
    }

    let v = merge_return_vec(black_box(true), black_box(false));
    assert_eq!(v.len(), 10);
    let oob = panic::catch_unwind(AssertUnwindSafe(|| black_box(v[15])));
    assert!(oob.is_err(), "v[15] on len-10 vec must panic");

    #[inline(never)]
    fn nested_push_len_helper(s: &[u32], v: &[usize]) -> u32 {
        let mut sum = 0u32;
        for j in 0..v.len() {
            sum += s[j];
        }
        sum
    }

    let s = black_box([10u32, 20, 30]);
    let mut doubled = Vec::new();
    for _ in 0..2 {
        for i in 0..s.len() {
            doubled.push(i);
        }
    }
    let nested_oob = panic::catch_unwind(AssertUnwindSafe(|| nested_push_len_helper(&s, &doubled)));
    assert!(nested_oob.is_err(), "s[j] for j < 2*s.len() must panic");
}

#[test]
fn slice_from_ref_struct_field_and_as_chunks_non_scalar() {
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Rec {
        x: i32,
        y: String,
    }

    let rec = black_box(Rec {
        x: 77,
        y: String::from("field"),
    });
    let sx = std::slice::from_ref(&rec.x);
    assert_eq!(sx.len(), 1);
    assert_eq!(sx[0], 77);

    let strings = black_box(vec![
        String::from("a"),
        String::from("b"),
        String::from("c"),
        String::from("d"),
        String::from("e"),
    ]);
    let (chunks, rem) = strings.as_chunks::<2>();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0], [String::from("a"), String::from("b")]);
    assert_eq!(chunks[1], [String::from("c"), String::from("d")]);
    assert_eq!(rem, &[String::from("e")]);

    let mut pairs = black_box(vec![
        (1i32, String::from("one")),
        (2, String::from("two")),
        (3, String::from("three")),
        (4, String::from("four")),
    ]);
    let (mchunks, mrem) = pairs.as_chunks_mut::<2>();
    assert!(mrem.is_empty());
    mchunks[0][1].0 = 20;
    mchunks[0][1].1.push('!');
    mchunks[1].swap(0, 1);
    assert_eq!(pairs[1], (20, String::from("two!")));
    assert_eq!(pairs[2], (4, String::from("four")));
    assert_eq!(pairs[3], (3, String::from("three")));
}

#[test]
fn rc_arc_osstr_path_once_unwind_safe_and_hashmap_drain_capacity() {
    let os = OsStr::new("hello/world");
    let rc_os: Rc<OsStr> = Rc::from(os);
    let arc_os: Arc<OsStr> = Arc::from(os);
    assert_eq!(&*rc_os, os);
    assert_eq!(&*arc_os, os);

    let p = Path::new("/tmp/mires/test.rs");
    let rc_p: Rc<Path> = Rc::from(p);
    let arc_p: Arc<Path> = Arc::from(p);
    assert_eq!(&*rc_p, p);
    assert_eq!(&*arc_p, p);

    static ONCE: Once = Once::new();
    static ONCE_LOCK: OnceLock<u32> = OnceLock::new();
    static LAZY_LOCK: LazyLock<String> = LazyLock::new(|| String::from("lazy-ok"));

    let res = panic::catch_unwind(|| {
        ONCE.call_once(|| {});
        let _ = ONCE_LOCK.set(123);
        (*ONCE_LOCK.get().unwrap(), LAZY_LOCK.as_str())
    });
    assert_eq!(res.unwrap(), (123, "lazy-ok"));

    let mut map: HashMap<u32, String> = HashMap::with_capacity(64);
    for i in 0..20 {
        map.insert(i, format!("v{i}"));
    }
    let cap_before = map.capacity();
    let drained: Vec<_> = map.drain().collect();
    assert_eq!(drained.len(), 20);
    assert!(map.is_empty());
    assert!(
        map.capacity() >= cap_before,
        "HashMap::drain must preserve capacity ({} < {})",
        map.capacity(),
        cap_before
    );

    let mut set: HashSet<u32> = HashSet::with_capacity(64);
    for i in 0..16 {
        set.insert(i);
    }
    let set_cap_before = set.capacity();
    assert_eq!(set.drain().count(), 16);
    assert!(set.capacity() >= set_cap_before);
}

#[test]
fn native_vec_and_string_capacity_overflow_unwinds_and_reserved_locals_work() {
    let vec_res = panic::catch_unwind(|| {
        let mut v: Vec<u32> = Vec::new();
        v.reserve(usize::MAX);
        v.len()
    });
    assert!(vec_res.is_err(), "Vec::reserve(usize::MAX) must unwind");

    let str_res = panic::catch_unwind(|| {
        let mut s = String::new();
        s.reserve(usize::MAX);
        s.len()
    });
    assert!(str_res.is_err(), "String::reserve(usize::MAX) must unwind");

    // Local names colliding with JS Map/Set/TypedArray constructors + `_as_slice` returning None.
    #[inline(never)]
    fn foo_as_slice(flag: bool) -> Option<Box<u32>> {
        if flag { Some(Box::new(9)) } else { None }
    }

    let Map = black_box(10i32);
    let Set = black_box(20i32);
    let Int32Array = black_box(30i32);
    let Float64Array = black_box(40i32);
    let mut btree = std::collections::BTreeMap::new();
    btree.insert(1u32, Map + Set + Int32Array + Float64Array);
    let mut acc = *btree.get(&1).unwrap();
    for i in 0..3 {
        if let Some(b) = foo_as_slice(black_box(i == 2)) {
            acc += *b as i32;
        }
    }
    assert_eq!(acc, 109);
}

#[test]
fn native_string_capacity_amortized_growth_and_clear() {
    use std::fmt::Write as _;

    // Matches upstream src/tools/miri/tests/pass/heap.rs across dev/release-size/release-speed.
    let mut s = black_box(String::new());
    assert_eq!(s.len(), 0);
    assert_eq!(s.capacity(), 0);
    s.push_str(black_box(""));
    assert_eq!(s.capacity(), 0);

    s.push_str(black_box("foobar"));
    assert_eq!(s.len(), 6);
    assert_eq!(s.capacity(), 8);

    s.clear();
    assert_eq!(s.len(), 0);
    assert_eq!(s.capacity(), 8);

    s.push_str(black_box("foobar"));
    assert_eq!(s.capacity(), 8);
    s.push_str(black_box("baz"));
    assert_eq!(s.len(), 9);
    assert_eq!(s.capacity(), 16);

    s.shrink_to_fit();
    assert_eq!(s.len(), 9);
    assert_eq!(s.capacity(), 9);

    // push(char), extend_from_within, replace_range, clone_from, reserve, reserve_exact, write!
    let mut c = black_box(String::new());
    c.push(black_box('x'));
    assert_eq!(c.capacity(), 8);
    c.clear();
    assert_eq!(c.capacity(), 8);

    let mut r = black_box(String::with_capacity(4));
    r.push_str("ok");
    assert_eq!(r.capacity(), 4);
    r.reserve_exact(10);
    assert!(r.capacity() >= 12);
    r.reserve(20);
    assert!(r.capacity() >= 22);

    let mut cloned = black_box(String::new());
    cloned.clone_from(&s);
    assert_eq!(cloned, "foobarbaz");
    assert!(cloned.capacity() >= 9);
    cloned.clear();
    assert!(cloned.capacity() >= 9);

    let mut rep = black_box(String::from("ab"));
    rep.replace_range(1..1, "123456");
    assert_eq!(rep, "a123456b");
    assert!(rep.capacity() >= 8);
    rep.extend_from_within(0..2);
    assert_eq!(rep, "a123456ba1");
    assert!(rep.capacity() >= 10);

    let mut w = black_box(String::new());
    write!(&mut w, "hello {}", black_box(42)).unwrap();
    assert_eq!(w, "hello 42");
    let w_cap = w.capacity();
    assert!(w_cap >= 8);
    w.clear();
    assert_eq!(w.capacity(), w_cap);
}

#[test]
fn boxed_slice_into_vec_in_place_iterator_preserves_pointer_identity() {
    // Matches upstream alloctests slice::test_in_place_iterator_specialization across scalar types.
    let src: Box<[usize]> = black_box(Box::new([1, 2, 3]));
    let src_ptr = src.as_ptr();
    let sink: Box<[usize]> = src
        .into_vec()
        .into_iter()
        .map(std::convert::identity)
        .collect();
    let sink_ptr = sink.as_ptr();
    assert_eq!(src_ptr, sink_ptr);
    assert_eq!(src_ptr as usize, sink_ptr as usize);
    assert_eq!(&*sink, &[1, 2, 3]);

    // Pre-minted address (before into_vec) must also match after in-place specialization.
    let src_i32: Box<[i32]> = black_box(Box::new([10, -20, 30, -40]));
    let src_i32_ptr = src_i32.as_ptr();
    let src_i32_addr = src_i32_ptr as usize;
    let sink_i32: Box<[i32]> = src_i32
        .into_vec()
        .into_iter()
        .map(|x| x.wrapping_mul(2))
        .collect();
    assert_eq!(src_i32_ptr, sink_i32.as_ptr());
    assert_eq!(src_i32_addr, sink_i32.as_ptr() as usize);
    assert_eq!(&*sink_i32, &[20, -40, 60, -80]);

    let src_u8: Box<[u8]> = black_box(Box::new([7, 8, 9, 10]));
    let src_u8_ptr = src_u8.as_ptr();
    let sink_u8: Box<[u8]> = src_u8
        .into_vec()
        .into_iter()
        .map(std::convert::identity)
        .collect();
    assert_eq!(src_u8_ptr, sink_u8.as_ptr());
    assert_eq!(&*sink_u8, &[7, 8, 9, 10]);

    // Separate live allocations must keep distinct identities, and growing `sink.into_vec()` past
    // original capacity must remain valid (note `GlobalAlloc::realloc` may legally grow in place).
    let other: Box<[usize]> = black_box(Box::new([1, 2, 3]));
    assert_ne!(src_ptr, other.as_ptr());
    assert_ne!(src_ptr as usize, other.as_ptr() as usize);
    let mut grown = sink.into_vec();
    for i in 0..64usize {
        grown.push(i);
    }
    assert_eq!(grown.len(), 67);
    assert_eq!(&grown[..3], &[1, 2, 3]);
    assert_eq!(grown[66], 63);
    assert_ne!(grown.as_ptr(), other.as_ptr());
}

#[test]
fn zst_array_field_at_nonzero_offset_preserves_aligned_non_null_pointer() {
    #[repr(C)]
    struct ArrayVecZero {
        len: u32,
        xs: [std::mem::MaybeUninit<i32>; 0],
    }

    #[repr(C)]
    struct OuterZero {
        pad: u64,
        inner: ArrayVecZero,
    }

    let v = black_box(ArrayVecZero { len: 0, xs: [] });
    let base = (&v as *const ArrayVecZero) as usize;
    let xs_slice: &[std::mem::MaybeUninit<i32>] = &v.xs;
    let xs_ptr = black_box(v.xs.as_ptr());
    let slice_ptr = black_box(xs_slice.as_ptr());
    assert_eq!(xs_slice.len(), 0);
    assert!(!xs_ptr.is_null());
    assert!(!slice_ptr.is_null());
    assert_eq!(
        (xs_ptr as usize).wrapping_sub(base),
        std::mem::offset_of!(ArrayVecZero, xs)
    );
    assert_eq!(xs_ptr as usize, slice_ptr as usize);
    assert_eq!((xs_ptr as usize) % std::mem::align_of::<i32>(), 0);
    assert!(std::ptr::NonNull::new(xs_ptr.cast_mut()).is_some());

    let outer = black_box(OuterZero {
        pad: 7,
        inner: ArrayVecZero { len: 0, xs: [] },
    });
    let obase = (&outer as *const OuterZero) as usize;
    let oxs_ptr = black_box(outer.inner.xs.as_ptr());
    assert!(!oxs_ptr.is_null());
    assert_eq!(
        (oxs_ptr as usize).wrapping_sub(obase),
        std::mem::offset_of!(OuterZero, inner) + std::mem::offset_of!(ArrayVecZero, xs)
    );
    assert_eq!((oxs_ptr as usize) % std::mem::align_of::<i32>(), 0);
}

#[test]
fn stdlib_os_string_fmt_write_ascii_ext_and_process_child_handles() {
    use std::ffi::OsString;
    use std::fmt::Write as _;
    use std::io::{Read, Write};
    use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Stdio};

    let mut os = black_box(OsString::new());
    write!(&mut os, "count={}!", black_box(42)).unwrap();
    os.write_char('?').unwrap();
    assert_eq!(os.to_str(), Some("count=42!?"));

    #[allow(deprecated)]
    {
        use std::ascii::AsciiExt;
        assert!(AsciiExt::is_ascii(&black_box(b'a')));
        assert_eq!(AsciiExt::to_ascii_uppercase(black_box("rust")), "RUST");
        assert_eq!(
            AsciiExt::to_ascii_lowercase(black_box(b"MIRES".as_slice())),
            b"mires"
        );
        let mut ch = black_box('z');
        AsciiExt::make_ascii_uppercase(&mut ch);
        assert_eq!(ch, 'Z');
        assert!(AsciiExt::eq_ignore_ascii_case(black_box("AbC"), "aBc"));
    }

    fn exercise_child_types(mut child: Option<Child>) {
        if let Some(ref mut c) = child {
            let stdin: Option<ChildStdin> = c.stdin.take();
            let stdout: Option<ChildStdout> = c.stdout.take();
            let stderr: Option<ChildStderr> = c.stderr.take();
            if let Some(mut s) = stdin {
                let _ = s.write(b"x");
                let _ = (&s).write(b"x");
                let _ = format!("{s:?}");
                let _: Stdio = Stdio::from(s);
            }
            if let Some(mut s) = stdout {
                let mut buf = [0u8; 4];
                let _ = s.read(&mut buf);
                let _ = format!("{s:?}");
                let _: Stdio = Stdio::from(s);
            }
            if let Some(mut s) = stderr {
                let mut buf = [0u8; 4];
                let _ = s.read(&mut buf);
                let _ = format!("{s:?}");
                let _: Stdio = Stdio::from(s);
            }
        }
    }

    exercise_child_types(black_box(None));
}

#[test]
fn float_boxed_cells_and_arrays_preserve_neg_nan_sign_and_total_cmp() {
    #[inline(never)]
    fn parse_and_total_cmp_f64(s: &str) -> (bool, f32) {
        let value = s.parse::<f64>().unwrap();
        let matches_f32 = value.total_cmp(&f64::from(value as f32)).is_eq();
        (matches_f32, value as f32)
    }

    #[inline(never)]
    fn take_ref_f64(x: f64) -> (u64, core::cmp::Ordering) {
        let mut local = black_box(x);
        let r: &mut f64 = black_box(&mut local);
        *r = black_box(x);
        let cmp = r.total_cmp(&black_box(x));
        (r.to_bits(), cmp)
    }

    #[inline(never)]
    fn take_ref_f32(x: f32) -> (u32, core::cmp::Ordering) {
        let mut local = black_box(x);
        let r: &mut f32 = black_box(&mut local);
        *r = black_box(x);
        let cmp = r.total_cmp(&black_box(x));
        (r.to_bits(), cmp)
    }

    // Mirrors `ron::parse::ParsedFloat::parse("-NaN")` + `F32::total_cmp` across dev/release.
    let (pos_eq, pos_f32) = parse_and_total_cmp_f64(black_box("NaN"));
    let (neg_eq, neg_f32) = parse_and_total_cmp_f64(black_box("-NaN"));
    assert!(pos_eq && pos_f32.is_nan());
    assert!(neg_eq && neg_f32.is_nan());

    let neg_nan_64 = black_box(-f64::NAN);
    let neg_nan_32 = black_box(-f32::NAN);

    // V8 (Node/Deno) and native preserve NaN sign bits; JSC (Bun) NaN-boxes all JSValues to
    // canonical positive NaN. Assert exact sign preservation whenever the host preserves `-NaN`.
    if neg_nan_64.is_sign_negative() {
        assert_eq!(pos_f32.total_cmp(&f32::NAN), core::cmp::Ordering::Equal);
        assert_eq!(neg_f32.total_cmp(&(-f32::NAN)), core::cmp::Ordering::Equal);
        assert_ne!(neg_f32.total_cmp(&f32::NAN), core::cmp::Ordering::Equal);

        let (bits64, ord64) = take_ref_f64(neg_nan_64);
        assert_eq!(bits64, neg_nan_64.to_bits());
        assert_eq!(ord64, core::cmp::Ordering::Equal);

        let (bits32, ord32) = take_ref_f32(neg_nan_32);
        assert_eq!(bits32, neg_nan_32.to_bits());
        assert_eq!(ord32, core::cmp::Ordering::Equal);

        let rep64 = black_box([neg_nan_64; 4]);
        assert_eq!(rep64[0].to_bits(), neg_nan_64.to_bits());
        assert_eq!(rep64[3].to_bits(), neg_nan_64.to_bits());

        let rep32 = black_box([neg_nan_32; 4]);
        assert_eq!(rep32[0].to_bits(), neg_nan_32.to_bits());
        assert_eq!(rep32[3].to_bits(), neg_nan_32.to_bits());

        let lit64 = black_box([1.5_f64, neg_nan_64]);
        assert_eq!(lit64[1].to_bits(), neg_nan_64.to_bits());

        let lit32 = black_box([1.5_f32, neg_nan_32]);
        assert_eq!(lit32[1].to_bits(), neg_nan_32.to_bits());
    }
}

#[test]
fn dangling_tagged_pointer_byte_offset_roundtrip_without_refusal() {
    // Mirrors `once_cell::imp::strict::with_addr` pointer-tagging roundtrip on low sentinel
    // addresses (`0 -> 1 -> 0`, `0 -> 2 -> 0`) across indirect structs, scalars, and POD structs.
    #[repr(align(4))]
    struct WaiterLike {
        a: Cell<Option<u64>>,
        b: Cell<bool>,
        next: *mut WaiterLike,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Pod16 {
        lo: u64,
        hi: u64,
    }

    #[inline(never)]
    fn with_addr_roundtrip<T>(ptr: *mut T, addr: usize) -> *mut T {
        let delta = (addr as isize).wrapping_sub(ptr.addr() as isize);
        ptr.cast::<u8>().wrapping_offset(delta).cast::<T>()
    }

    let w0: *mut WaiterLike = core::ptr::without_provenance_mut(0);
    let w1 = black_box(with_addr_roundtrip(black_box(w0), 1));
    assert_eq!(w1.addr(), 1);
    assert!(!w1.is_null());
    let w_back = black_box(with_addr_roundtrip(w1, 0));
    assert!(w_back.is_null());
    assert_eq!(w_back.addr(), 0);
    let w2 = black_box(with_addr_roundtrip(w1, 2));
    assert_eq!(w2.addr(), 2);
    assert!(with_addr_roundtrip(w2, 0).is_null());

    let s0: *mut u64 = core::ptr::without_provenance_mut(0);
    let s1 = black_box(with_addr_roundtrip(black_box(s0), 1));
    assert_eq!(s1.addr(), 1);
    assert!(with_addr_roundtrip(s1, 0).is_null());

    let p0: *mut Pod16 = core::ptr::without_provenance_mut(0);
    let p1 = black_box(with_addr_roundtrip(black_box(p0), 1));
    assert_eq!(p1.addr(), 1);
    assert!(with_addr_roundtrip(p1, 0).is_null());
}

#[test]
fn full_span_as_chunks_pointer_alignment_and_addr_avoid_boxes_cycle() {
    // Mirrors `twox-hash` (`backported_as_chunks`) and `encoding_rs` (`utf16_valid_up_to`) where
    // `slice.len() == N` produces a 1-chunk full-span view whose element must not alias the
    // backing array inside `_boxes` and cause infinite recursion in `_addr_resolve`.
    let v8 = black_box(vec![1u8, 2, 3, 4]);
    let (chunks8, rem8) = v8.as_chunks::<4>();
    assert_eq!(chunks8.len(), 1);
    assert!(rem8.is_empty());
    let c8: &[u8; 4] = black_box(&chunks8[0]);
    assert!(c8.as_ptr().is_aligned());
    assert_eq!(c8.as_ptr().addr(), v8.as_ptr().addr());
    assert_eq!(c8, &[1, 2, 3, 4]);

    let mut v16 = black_box(vec![10u16, 20, 30, 40, 50, 60, 70, 80]);
    let (chunks16, rem16) = v16.as_chunks_mut::<8>();
    assert_eq!(chunks16.len(), 1);
    assert!(rem16.is_empty());
    let c16: &mut [u16; 8] = black_box(&mut chunks16[0]);
    assert!(c16.as_ptr().is_aligned());
    c16[0] = 99;
    assert_eq!(c16.as_ptr().addr(), v16.as_ptr().addr());
    assert_eq!(v16[0], 99);
}

#[test]
fn mutated_const_array_local_not_folded_by_range_analysis() {
    // Mirrors `bs58::tests::encode::test_encode`: `let mut bytes = FILLER;` starts as a
    // `ConstTree::Aggregate([b'~'; 64])` local array, is mutated in place through `&mut [u8]` /
    // `&mut str`, and then indexed at a dynamic position `bytes[len]` compared against `0`.
    // Range analysis must never infer `[126, 126]` on a mutated by-value `ConstTree::Aggregate`.
    const FILLER: [u8; 64] = [b'~'; 64];

    #[inline(never)]
    fn write_ascii_and_nul(dst: &mut str, payload: &[u8]) {
        // SAFETY-free: mutate through `&mut str` -> `as_bytes_mut` would be unsafe, so use
        // safe `copy_from_slice` on `&mut [u8]` via a helper taking `&mut [u8]` + `&mut str` check.
        let _ = dst;
        let _ = payload;
    }

    #[inline(never)]
    fn overwrite_with_nul(buf: &mut [u8], pos: usize) {
        for b in &mut buf[..pos] {
            *b = b'A';
        }
        buf[pos] = 0;
    }

    for len in [1usize, 4, 17, 31] {
        let mut bytes = FILLER;
        bytes[len - 1..=len].copy_from_slice("Ę".as_bytes());
        let s = core::str::from_utf8_mut(&mut bytes[..]).unwrap();
        assert!(s.len() == 64);
        write_ascii_and_nul(s, b"ok");
        overwrite_with_nul(&mut bytes[..], black_box(len));
        assert_eq!(0, bytes[len], "mutated const-array element at {len}");
        assert_eq!(&FILLER[len + 1..], &bytes[len + 1..]);
    }
}

#[test]
fn closure_mutating_fieldless_none_enum_in_loop_not_folded_to_none() {
    // Mirrors `kurbo::bezpath::BezPath::control_box`: a local `Option<Rect>` starts as fieldless
    // `None`, is captured by `&mut` inside an `FnMut` closure invoked in a loop (mutating it in
    // place to `Some(Rect)`), and is then copied/consumed after the loop via `unwrap_or_default()`.
    // `partial_escape::copy_elide` Pattern 1a must never rematerialize `Copy(cbox)` as fresh `None`.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct Rect4 {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
    }

    impl Rect4 {
        #[inline(never)]
        fn from_pt(x: f64, y: f64) -> Self {
            Self {
                x0: x,
                y0: y,
                x1: x,
                y1: y,
            }
        }

        #[inline(never)]
        fn union_pt(self, x: f64, y: f64) -> Self {
            Self {
                x0: self.x0.min(x),
                y0: self.y0.min(y),
                x1: self.x1.max(x),
                y1: self.y1.max(y),
            }
        }
    }

    #[inline(never)]
    fn control_box_like(pts: &[(f64, f64)]) -> Rect4 {
        let mut cbox: Option<Rect4> = None;
        let mut add_pts = |slice: &[(f64, f64)]| {
            for &(x, y) in slice {
                cbox = match cbox {
                    Some(r) => Some(r.union_pt(x, y)),
                    None => Some(Rect4::from_pt(x, y)),
                };
            }
        };
        for &p in pts {
            add_pts(&[p]);
        }
        cbox.unwrap_or_default()
    }

    let pts = black_box(vec![(50.0, 50.0), (350.0, 120.0), (100.0, 300.0)]);
    assert_eq!(
        control_box_like(&pts),
        Rect4 {
            x0: 50.0,
            y0: 50.0,
            x1: 350.0,
            y1: 300.0,
        }
    );
    assert_eq!(control_box_like(black_box(&[])), Rect4::default());
}

#[test]
fn pooled_small_const_byte_slices_preserve_nonzero_offset_across_abi_flat() {
    // Mirrors `csv::serializer::tests::bytes`: when 16+ small immutable `[u8; 1..=64]` slices
    // trigger Stage 6 `hoist_consts::pool_small_slice_consts` into a shared `$sp_b` buffer at
    // non-zero `$o`, `abi_flat::zero_offset` must never specialize a callee taking `&[u8]` as
    // `ZeroOffsetSlice` (`off === 0`) and silently read from offset 0 of `$sp_b`.
    #[inline(never)]
    fn digest_only_const_slices(s: &[u8]) -> Vec<u8> {
        s.to_vec()
    }

    let mut acc = 0usize;
    let pool: [&[u8]; 18] = [
        b"quux",
        b"a\xffb",
        b"d",
        b"xyz\xff\xffx",
        b"label",
        b"prop1",
        b"prop2",
        b"foobar",
        b"alpha01",
        b"beta02",
        b"gamma03",
        b"delta04",
        b"epsilon05",
        b"zeta06",
        b"eta07",
        b"theta08",
        b"iota09",
        b"how\nare\n\"you\"?",
    ];
    for item in pool {
        acc = acc.wrapping_add(black_box(item).len());
    }
    assert!(acc > 0);
    let got = digest_only_const_slices(b"how\nare\n\"you\"?");
    assert_eq!(got, b"how\nare\n\"you\"?");
    assert_eq!(digest_only_const_slices(b"theta08"), b"theta08");
}

#[test]
fn newtype_raii_drop_guard_over_option_runs_drop_when_none() {
    // Mirrors Leptos `SetObserverOnDrop(Option<AnySubscriber>)` / `SetOwnerOnDrop(Option<Owner>)`:
    // `enum_repr` erases single-field newtypes over `NullNiche` `Option<T>`, and `DropGlue::Direct`
    // must NOT peel transparent/newtype-erased wrappers when adding `if (val !== null)` guards,
    // otherwise `Drop::drop` is silently skipped whenever the wrapped `Option` is `None`.
    use std::cell::RefCell;
    use std::sync::{Arc, RwLock, Weak};

    thread_local! {
        static ACTIVE: RefCell<Option<Arc<u32>>> = const { RefCell::new(None) };
    }

    struct ResetGuard(Option<Arc<u32>>);

    impl Drop for ResetGuard {
        fn drop(&mut self) {
            let prev = self.0.take();
            ACTIVE.with(|slot| {
                *slot.borrow_mut() = prev;
            });
        }
    }

    #[repr(transparent)]
    struct TransparentResetGuard(Option<Arc<u32>>);

    impl Drop for TransparentResetGuard {
        fn drop(&mut self) {
            let prev = self.0.take();
            ACTIVE.with(|slot| {
                *slot.borrow_mut() = prev;
            });
        }
    }

    #[inline(never)]
    fn push_guard(next: Option<Arc<u32>>) -> ResetGuard {
        let prev = ACTIVE.with(|slot| core::mem::replace(&mut *slot.borrow_mut(), next));
        ResetGuard(prev)
    }

    #[inline(never)]
    fn push_transparent_guard(next: Option<Arc<u32>>) -> TransparentResetGuard {
        let prev = ACTIVE.with(|slot| core::mem::replace(&mut *slot.borrow_mut(), next));
        TransparentResetGuard(prev)
    }

    {
        let _g1 = push_guard(Some(Arc::new(11)));
        assert_eq!(ACTIVE.with(|s| s.borrow().as_deref().copied()), Some(11));
        {
            let _g2 = push_guard(Some(Arc::new(22)));
            assert_eq!(ACTIVE.with(|s| s.borrow().as_deref().copied()), Some(22));
        }
        assert_eq!(ACTIVE.with(|s| s.borrow().as_deref().copied()), Some(11));
    }
    // `_g1` held `None` (the previous `ACTIVE`); its `Drop::drop` MUST have restored `None`!
    assert_eq!(ACTIVE.with(|s| s.borrow().as_deref().copied()), None);

    {
        let _tg = push_transparent_guard(Some(Arc::new(33)));
        assert_eq!(ACTIVE.with(|s| s.borrow().as_deref().copied()), Some(33));
    }
    assert_eq!(ACTIVE.with(|s| s.borrow().as_deref().copied()), None);

    // Also exercise `Arc::new_cyclic` + `RwLock` scalar state (`read`/`try_read`/`write`/`try_write`/poison).
    struct Node {
        self_weak: Weak<Node>,
        lock: RwLock<u32>,
    }
    let node = Arc::new_cyclic(|weak| Node {
        self_weak: weak.clone(),
        lock: RwLock::new(7),
    });
    assert!(node.self_weak.upgrade().is_some());
    {
        let r1 = node.lock.read().unwrap();
        let r2 = node.lock.try_read().unwrap();
        assert_eq!(*r1 + *r2, 14);
        assert!(node.lock.try_write().is_err());
    }
    {
        let mut w = node.lock.write().unwrap();
        assert!(node.lock.try_read().is_err());
        assert!(node.lock.try_write().is_err());
        *w += 5;
    }
    assert_eq!(*node.lock.read().unwrap(), 12);
}

#[test]
fn gvn_stale_vec_read_after_mutation_across_deref() {
    // Review B #1: reading a Vec element through `&[T]` returned by `Deref::deref`, mutating the
    // Vec through `&mut Vec<T>`, and reading again must never CSE the second read to the stale
    // value across release profiles.
    #[inline(never)]
    fn mutate_first(v: &mut Vec<u32>, next: u32) {
        v[0] = next;
    }

    #[inline(never)]
    fn read_mutate_read(v: &mut Vec<u32>) -> (u32, u32) {
        let before = v[0];
        mutate_first(v, before + 10);
        let after = v[0];
        (before, after)
    }

    let mut v = black_box(vec![7u32, 8, 9]);
    assert_eq!(read_mutate_read(&mut v), (7, 17));
    assert_eq!(read_mutate_read(&mut v), (17, 27));
}

#[test]
fn nested_struct_and_tuple_field_store_through_not_lost() {
    // Review B #2: assigning `o.b = new_value` where `b` is a nested struct or tuple field must
    // mutate `o.b` in place rather than writing to a detached copy.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Inner {
        a: u32,
        b: u32,
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Outer {
        tag: u32,
        inner: Inner,
        pair: (u32, u32),
    }

    #[inline(never)]
    fn update_nested(o: &mut Outer, next: Inner, next_pair: (u32, u32)) {
        let slot: &mut Inner = &mut o.inner;
        *slot = next;
        let pslot: &mut (u32, u32) = &mut o.pair;
        *pslot = next_pair;
    }

    let mut o = black_box(Outer {
        tag: 1,
        inner: Inner { a: 10, b: 20 },
        pair: (30, 40),
    });
    update_nested(
        &mut o,
        black_box(Inner { a: 100, b: 200 }),
        black_box((300, 400)),
    );
    assert_eq!(o.tag, 1);
    assert_eq!(o.inner, Inner { a: 100, b: 200 });
    assert_eq!(o.pair, (300, 400));
}

#[test]
fn vec_shrink_bounds_check_not_elided_after_pop_or_truncate() {
    // Review B #3: caching `let n = v.len();`, shrinking `v`, and indexing `v[i]` under `i < n`
    // must panic out-of-bounds instead of returning stale backing storage.
    #[inline(never)]
    fn read_after_pop(mut v: Vec<u32>, i: usize) -> u32 {
        let n = v.len();
        v.pop();
        if i < n { v[i] } else { 0 }
    }

    #[inline(never)]
    fn read_after_truncate(mut v: Vec<u32>, i: usize) -> u32 {
        let n = v.len();
        v.truncate(1);
        if i < n { v[i] } else { 0 }
    }

    assert_eq!(
        read_after_pop(black_box(vec![10, 20, 30]), black_box(1)),
        20
    );
    assert!(
        std::panic::catch_unwind(|| read_after_pop(black_box(vec![10, 20, 30]), black_box(2)))
            .is_err(),
        "indexing at old last element after Vec::pop must panic"
    );
    assert!(
        std::panic::catch_unwind(|| {
            read_after_truncate(black_box(vec![10, 20, 30]), black_box(2))
        })
        .is_err(),
        "indexing past truncated length must panic"
    );
}

#[test]
fn collections_preserve_custom_clone_on_single_field_wrappers() {
    // Review B #4 & #5: `Vec`, `HashSet`, `BinaryHeap`, and `HashMap` (both keys and values,
    // including composite keys like `(u32, u32)`) must run custom `Clone` on single-field wrappers
    // around primitives rather than shallow-copying the scalar payload.
    use std::cell::Cell;
    use std::collections::{BinaryHeap, HashMap, HashSet};

    thread_local! {
        static CLONE_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct CountedU32(u32);

    impl Clone for CountedU32 {
        fn clone(&self) -> Self {
            CLONE_COUNT.with(|c| c.set(c.get() + 1));
            Self(self.0)
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct OffsetBool(bool);

    impl Clone for OffsetBool {
        fn clone(&self) -> Self {
            CLONE_COUNT.with(|c| c.set(c.get() + 1));
            Self(!self.0)
        }
    }

    CLONE_COUNT.with(|c| c.set(0));

    let v = black_box(vec![CountedU32(1), CountedU32(2), CountedU32(3)]);
    let v2 = v.clone();
    assert_eq!(v2.len(), 3);
    assert_eq!(CLONE_COUNT.with(Cell::get), 3);

    let mut set = HashSet::new();
    set.insert(CountedU32(10));
    set.insert(CountedU32(20));
    let set2 = black_box(&set).clone();
    assert_eq!(set2.len(), 2);
    assert_eq!(CLONE_COUNT.with(Cell::get), 5);

    let mut heap = BinaryHeap::new();
    heap.push(CountedU32(5));
    heap.push(CountedU32(9));
    let heap2 = black_box(&heap).clone();
    assert_eq!(heap2.len(), 2);
    assert_eq!(CLONE_COUNT.with(Cell::get), 7);

    let mut map_k: HashMap<CountedU32, u32> = HashMap::new();
    map_k.insert(CountedU32(1), 100);
    map_k.insert(CountedU32(2), 200);
    let map_k2 = black_box(&map_k).clone();
    assert_eq!(map_k2.len(), 2);
    assert_eq!(CLONE_COUNT.with(Cell::get), 9);

    let mut map_v: HashMap<(u32, u32), OffsetBool> = HashMap::new();
    map_v.insert((1, 2), OffsetBool(false));
    map_v.insert((3, 4), OffsetBool(true));
    let map_v2 = black_box(&map_v).clone();
    assert_eq!(map_v2.get(&(1, 2)), Some(&OffsetBool(true)));
    assert_eq!(map_v2.get(&(3, 4)), Some(&OffsetBool(false)));
    assert_eq!(CLONE_COUNT.with(Cell::get), 11);
}

#[test]
fn box_dyn_trait_method_taking_self_box_self_for_non_zst() {
    // Review B #6: calling a `dyn Trait` method taking `self: Box<Self>` must succeed for
    // non-ZST concrete types across dev and all release profiles.
    trait ConsumeBox {
        fn consume(self: Box<Self>, delta: i32) -> i32;
    }

    struct NonZst {
        base: i32,
        extra: i32,
    }

    impl ConsumeBox for NonZst {
        fn consume(self: Box<Self>, delta: i32) -> i32 {
            self.base * 10 + self.extra + delta
        }
    }

    #[inline(never)]
    fn run(b: Box<dyn ConsumeBox>, delta: i32) -> i32 {
        b.consume(delta)
    }

    let boxed: Box<dyn ConsumeBox> = black_box(Box::new(NonZst { base: 4, extra: 2 }));
    assert_eq!(run(boxed, black_box(5)), 47);
}

#[test]
fn rc_make_mut_small_option_bool_zst_as_ptr_and_detached_weak_aliasing() {
    // Review A (Rc/Arc detached weak aliasing) + Review B #7 (`Rc::make_mut` on shared
    // `Rc<Option<bool>>`) + ZST `Rc::as_ptr(&r) == &*r` + `Weak::as_ptr` stability.
    use std::rc::{Rc, Weak as RcWeak};
    use std::sync::{Arc, Weak as ArcWeak};

    // 1. Review B #7: shared `Rc<Option<bool>>` make_mut clones without panicking in dev/release.
    let mut r1 = black_box(Rc::new(Some(true)));
    let r2 = Rc::clone(&r1);
    *Rc::make_mut(&mut r1) = Some(false);
    assert_eq!(*r1, Some(false));
    assert_eq!(*r2, Some(true));

    // 2. ZST `Rc::as_ptr(&r)` matches `&*r` pointer address.
    #[derive(Debug, PartialEq, Eq)]
    struct MyZst;
    let rz = black_box(Rc::new(MyZst));
    let deref_ptr: *const MyZst = &*rz;
    let as_ptr: *const MyZst = Rc::as_ptr(&rz);
    assert_eq!(as_ptr, deref_ptr);

    // 3. Review A Critical: detaching a shared `Rc`/`Arc` via `make_mut` must NOT cause an
    //    existing `Weak` pointing at the original allocation to upgrade to the detached clone.
    let mut rc_a = black_box(Rc::new(10u32));
    let weak_a: RcWeak<u32> = Rc::downgrade(&rc_a);
    let orig_ptr = Rc::as_ptr(&rc_a);
    assert_eq!(weak_a.as_ptr(), orig_ptr);
    let rc_b = Rc::clone(&rc_a);
    *Rc::make_mut(&mut rc_a) = 99;
    assert_eq!(*rc_a, 99);
    assert_eq!(*rc_b, 10);
    assert_eq!(weak_a.upgrade().as_deref().copied(), Some(10));
    drop(rc_b);
    assert!(
        weak_a.upgrade().is_none(),
        "detached Weak<u32> must not upgrade to the make_mut clone"
    );
    assert_eq!(weak_a.as_ptr(), orig_ptr);
    assert_eq!(*rc_a, 99);

    let mut arc_a = black_box(Arc::new(String::from("orig")));
    let weak_arc: ArcWeak<String> = Arc::downgrade(&arc_a);
    let arc_orig_ptr = Arc::as_ptr(&arc_a);
    let arc_b = Arc::clone(&arc_a);
    Arc::make_mut(&mut arc_a).push_str("-mut");
    assert_eq!(arc_a.as_str(), "orig-mut");
    assert_eq!(arc_b.as_str(), "orig");
    assert_eq!(
        weak_arc.upgrade().as_deref().map(String::as_str),
        Some("orig")
    );
    drop(arc_b);
    assert!(
        weak_arc.upgrade().is_none(),
        "detached Arc Weak must not upgrade to the make_mut clone"
    );
    assert_eq!(weak_arc.as_ptr(), arc_orig_ptr);
    assert_eq!(arc_a.as_str(), "orig-mut");

    // 4. `Rc::new_cyclic` pointer stability across init -> live -> drop.
    struct Cyclic {
        me: RcWeak<Cyclic>,
        val: u32,
    }
    let cyc = Rc::new_cyclic(|w| Cyclic {
        me: w.clone(),
        val: 123,
    });
    let live_ptr = Rc::as_ptr(&cyc);
    let deref_cyc_ptr: *const Cyclic = &*cyc;
    assert_eq!(live_ptr, deref_cyc_ptr);
    assert_eq!(cyc.me.as_ptr(), live_ptr);
    let weak_keep = cyc.me.clone();
    assert_eq!(weak_keep.upgrade().unwrap().val, 123);
    drop(cyc);
    assert!(weak_keep.upgrade().is_none());
    assert_eq!(weak_keep.as_ptr(), live_ptr);

    // 5. `ptr::eq(&*r, w.as_ptr())` and `w.as_ptr() as usize` remain stable across `Rc::drop`
    //    for indirect heap types (`Rc<String>`).
    let r_str = Rc::new(black_box(String::from("hi")));
    let w_str = Rc::downgrade(&r_str);
    let p_ref: *const String = &*r_str;
    let a_before = w_str.as_ptr() as usize;
    drop(r_str);
    let a_after = w_str.as_ptr() as usize;
    assert_eq!(a_before, a_after);
    assert!(core::ptr::eq(p_ref, w_str.as_ptr()));
}

#[test]
fn hashmap_into_keys_drops_values_tier1_drop_zst_and_empty_iter_huge_size_hint() {
    use std::cell::Cell;
    use std::collections::HashMap;

    thread_local! {
        static DROPS: Cell<usize> = const { Cell::new(0) };
    }

    struct DropVal(u32);
    impl Drop for DropVal {
        fn drop(&mut self) {
            let _ = self.0;
            DROPS.with(|c| c.set(c.get() + 1));
        }
    }

    struct DropZst;
    impl Drop for DropZst {
        fn drop(&mut self) {
            DROPS.with(|c| c.set(c.get() + 1));
        }
    }

    DROPS.with(|c| c.set(0));
    let mut m: HashMap<u32, DropVal> = HashMap::new();
    m.insert(1, DropVal(10));
    m.insert(2, DropVal(20));
    m.insert(3, DropVal(30));
    let keys: Vec<u32> = m.into_keys().collect();
    assert_eq!(keys.len(), 3);
    assert_eq!(
        DROPS.with(Cell::get),
        3,
        "HashMap::into_keys must drop every value"
    );

    // Partial iteration + drop of IntoKeys must drop remaining values too.
    DROPS.with(|c| c.set(0));
    let mut m2: HashMap<String, DropVal> = HashMap::new();
    m2.insert("a".to_owned(), DropVal(1));
    m2.insert("b".to_owned(), DropVal(2));
    {
        let mut it = m2.into_keys();
        let _ = it.next();
    }
    assert_eq!(
        DROPS.with(Cell::get),
        2,
        "dropping IntoKeys iterator must drop remaining values"
    );

    // Tier-1 HashMap<u32, DropZst> retain / clear / drop must run DropZst::drop.
    DROPS.with(|c| c.set(0));
    let mut mz: HashMap<u32, DropZst> = HashMap::new();
    mz.insert(1, DropZst);
    mz.insert(2, DropZst);
    mz.insert(3, DropZst);
    mz.retain(|k, _| *k == 2);
    assert_eq!(DROPS.with(Cell::get), 2);
    mz.clear();
    assert_eq!(DROPS.with(Cell::get), 3);

    // Default IntoIter drop with key Drop must not crash on null iterator handle.
    let empty_iter: std::collections::hash_map::IntoIter<String, u32> = Default::default();
    drop(empty_iter);

    // Empty iterator claiming huge size_hint must not panic when collected into Vec.
    struct LyingEmpty;
    impl Iterator for LyingEmpty {
        type Item = u32;
        fn next(&mut self) -> Option<Self::Item> {
            None
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            (usize::MAX, None)
        }
    }
    let collected: Vec<u32> = black_box(LyingEmpty).collect();
    assert!(collected.is_empty());
}

#[test]
fn loop_reassigned_borrowed_indirect_local_preserves_identity_without_aliasing_moves() {
    // 1. A local struct overwritten on each iteration of a loop keeps stable stack address
    //    identity for `ptr::eq` and `HashSet<*const T>`.
    use std::collections::HashSet;

    struct Node {
        a: u32,
        b: u32,
    }

    let mut set = HashSet::new();
    let mut slot: Node;
    let mut prev: Option<*const Node> = None;
    for i in 0..black_box(3u32) {
        slot = Node { a: i, b: i + 10 };
        let p: *const Node = &slot;
        if let Some(q) = prev {
            assert!(
                core::ptr::eq(q, p),
                "ptr::eq failed on loop-reassigned local"
            );
            assert!(
                set.contains(&p),
                "HashSet::contains failed on loop-reassigned local"
            );
        }
        assert_eq!(slot.a + 10, slot.b);
        set.insert(p);
        prev = Some(p);
    }

    // 2. A local `String` that is both borrowed (`&name` for formatting) and moved out on some
    //    iterations (into `kept`) while dropped on subsequent iterations MUST clone on move so
    //    in-place identity-preserving overwrite on the next iteration never aliases or frees the
    //    previously moved `String` (regression caught in `mires-test::drive_runner`).
    let mut kept: Vec<String> = Vec::new();
    let mut lengths: Vec<usize> = Vec::new();
    for i in 0..black_box(4u32) {
        let name = format!("item-{i}-payload");
        let len_via_borrow = black_box(&name).len();
        lengths.push(len_via_borrow);
        if i % 2 == 0 {
            kept.push(name);
        } else {
            drop(name);
        }
    }
    assert_eq!(kept, vec!["item-0-payload", "item-2-payload"]);
    assert_eq!(lengths.len(), 4);

    // 3. A `Vec<Pair>` (eligible for `bare_arr_vec_types`) declared outside a loop and
    //    reassigned + borrowed inside a loop must preserve both vector contents/lengths AND
    //    stable `&Vec` address identity across iterations (catches missing `cyclic_cfg_blocks`
    //    store_weight in `scan_func_for_bare_arr_vecs_cached` and `.buf`/`.len` overwrite on a
    //    bare JS Array).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Pair {
        re: i32,
        im: i32,
    }

    let mut outer_vec: Vec<Pair>;
    let mut prev_vec_ptr: Option<*const Vec<Pair>> = None;
    let mut observed_lens = Vec::new();
    for &n in black_box(&[3usize, 5, 2]) {
        outer_vec = (0..n as i32).map(|k| Pair { re: k, im: k * 2 }).collect();
        let vp: *const Vec<Pair> = &outer_vec;
        if let Some(q) = prev_vec_ptr {
            assert!(
                core::ptr::eq(q, vp),
                "ptr::eq failed on loop-reassigned outer Vec"
            );
        }
        prev_vec_ptr = Some(vp);
        observed_lens.push((outer_vec.len(), outer_vec[n - 1].re, outer_vec[n - 1].im));
    }
    assert_eq!(observed_lens, vec![(3, 2, 4), (5, 4, 8), (2, 1, 2)]);
}

#[test]
fn loop_drop_flag_cell_and_moved_nested_field_overwrite_preserve_values() {
    use std::collections::BTreeMap;

    // 1. Loop-scoped key with a non-trivial Drop moved into a BTreeMap (matches
    //    `BTreeMap::bulk_build_from_sorted_iter` unwind-drop-flag `Cell` where `drop_inline`
    //    introduces a `BorrowView` on the loop-scoped cell). Each iteration must produce an
    //    independent key without overwriting previously inserted keys in place.
    #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct DropKey {
        origin: u32,
        tag: u32,
    }
    impl Drop for DropKey {
        fn drop(&mut self) {
            black_box(self.origin);
        }
    }

    let items: Vec<(DropKey, u32)> = (0..black_box(12u32))
        .map(|i| {
            (
                DropKey {
                    origin: i,
                    tag: i * 3 + 1,
                },
                i * 10,
            )
        })
        .collect();
    let map: BTreeMap<DropKey, u32> = items.into_iter().collect();
    assert_eq!(map.len(), 12);
    for (idx, (k, v)) in map.iter().enumerate() {
        let i = idx as u32;
        assert_eq!(k.origin, i);
        assert_eq!(k.tag, i * 3 + 1);
        assert_eq!(*v, i * 10);
    }

    // 2. Moved-out 2-level nested indirect field (`o.mid.inner`) overwritten afterwards must
    //    NOT mutate the moved-out value in place.
    #[derive(Debug, PartialEq, Eq)]
    struct Inner {
        x: i32,
        y: i32,
    }
    struct Mid {
        inner: Inner,
        extra: i32,
    }
    struct Outer {
        mid: Mid,
        other: i32,
    }
    let mut o = black_box(Outer {
        mid: Mid {
            inner: Inner { x: 1, y: 2 },
            extra: 3,
        },
        other: 4,
    });
    let moved_nested = o.mid.inner;
    o.mid.inner = black_box(Inner { x: 99, y: 100 });
    assert_eq!(moved_nested, Inner { x: 1, y: 2 });
    assert_eq!(o.mid.inner, Inner { x: 99, y: 100 });
    assert_eq!((o.mid.extra, o.other), (3, 4));

    // 3. Moved-out unborrowed field of an initialized struct overwritten afterwards (including
    //    across a loop) must NOT mutate the previously moved-out value in place.
    struct Assembled {
        a: Inner,
        b: Inner,
    }
    let mut asm = black_box(Assembled {
        a: Inner { x: 10, y: 20 },
        b: Inner { x: 30, y: 40 },
    });
    let moved_a = asm.a;
    asm.a = black_box(Inner { x: 77, y: 88 });
    assert_eq!(moved_a, Inner { x: 10, y: 20 });
    assert_eq!(asm.a, Inner { x: 77, y: 88 });
    assert_eq!(asm.b, Inner { x: 30, y: 40 });
}

#[test]
fn native_rc_pointer_identity_arrays_weak_unsizing_try_unwrap_and_dev_make_mut() {
    use std::collections::HashSet;
    use std::sync::{Arc, Weak as SyncWeak};

    // 1. Fixed-size arrays in Rc and Arc: Rc::as_ptr(&r) == &*r and Weak::as_ptr agrees before
    //    and after drop, and works in HashSet<*const [i32; 3]>.
    let r_arr = Rc::new([1i32, black_box(2), 3]);
    let p_rc = Rc::as_ptr(&r_arr);
    let p_ref: *const [i32; 3] = &*r_arr;
    assert!(core::ptr::eq(p_rc, p_ref), "Rc<[i32; 3]> as_ptr != &*r");
    let w_arr = Rc::downgrade(&r_arr);
    assert!(core::ptr::eq(w_arr.as_ptr(), p_rc));
    assert!(core::ptr::eq(w_arr.as_ptr(), p_ref));
    let mut ptr_set = HashSet::new();
    ptr_set.insert(p_rc);
    assert!(ptr_set.contains(&p_ref));
    assert!(ptr_set.contains(&w_arr.as_ptr()));
    let addr_before = p_rc.addr();
    assert_eq!(addr_before, p_ref.addr());
    drop(r_arr);
    assert!(core::ptr::eq(w_arr.as_ptr(), p_rc));
    assert_eq!(w_arr.as_ptr().addr(), addr_before);

    let a_arr = Arc::new([4i32, black_box(5), 6]);
    assert!(core::ptr::eq(Arc::as_ptr(&a_arr), &*a_arr));
    let aw_arr: SyncWeak<[i32; 3]> = Arc::downgrade(&a_arr);
    let ap_rc = Arc::as_ptr(&a_arr);
    drop(a_arr);
    assert!(core::ptr::eq(aw_arr.as_ptr(), ap_rc));

    // 2. Read-only Vec and Struct in Rc with live Weak.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct ReadOnlyBoxed {
        a: i32,
        b: i32,
    }
    let r_vec = Rc::new(vec![black_box(10i32), 20, 30]);
    assert!(core::ptr::eq(Rc::as_ptr(&r_vec), &*r_vec));
    let w_vec = Rc::downgrade(&r_vec);
    let pv = Rc::as_ptr(&r_vec);
    drop(r_vec);
    assert!(core::ptr::eq(w_vec.as_ptr(), pv));

    let r_ro = Rc::new(ReadOnlyBoxed {
        a: black_box(7),
        b: 8,
    });
    assert!(core::ptr::eq(Rc::as_ptr(&r_ro), &*r_ro));
    let w_ro = Rc::downgrade(&r_ro);
    let pro = Rc::as_ptr(&r_ro);
    drop(r_ro);
    assert!(core::ptr::eq(w_ro.as_ptr(), pro));

    // 3. Rc::try_unwrap / into_inner with and without live Weak: moved-out value must never
    //    reuse the dead Rc cell slot when taking its address or mutating via raw pointer.
    let r_take = Rc::new(ReadOnlyBoxed {
        a: black_box(42),
        b: 43,
    });
    let w_take = Rc::downgrade(&r_take);
    let p_old = Rc::as_ptr(&r_take);
    let mut owned = Rc::try_unwrap(r_take).expect("unique Rc");
    let p_owned: *const ReadOnlyBoxed = &owned;
    assert!(!core::ptr::eq(p_owned, p_old));
    assert!(!core::ptr::eq(p_owned, w_take.as_ptr()));
    owned.a = 99;
    assert_eq!(owned, ReadOnlyBoxed { a: 99, b: 43 });

    let r_inner = Rc::new(ReadOnlyBoxed {
        a: black_box(55),
        b: 56,
    });
    let p_inner = Rc::as_ptr(&r_inner);
    let p_inner_ref: *const ReadOnlyBoxed = &*r_inner;
    assert!(core::ptr::eq(p_inner, p_inner_ref));
    let owned2 = Rc::into_inner(r_inner).expect("unique Rc");
    let p_owned2: *const ReadOnlyBoxed = &owned2;
    assert!(!core::ptr::eq(p_owned2, p_inner));
    assert!(!core::ptr::eq(p_owned2, p_inner_ref));
    assert_eq!(owned2.a, 55);

    // 3b. Pointer-identity checks computed BEFORE Rc::make_mut / drop and consumed AFTER must
    //     not sink `&*r as *const T` (`__rt.box`) past the detach or drop.
    #[inline(never)]
    fn check_fixed_before_drop() -> bool {
        let r = Rc::new([1, black_box(2), 3]);
        core::ptr::eq(Rc::as_ptr(&r), &*r)
    }
    #[inline(never)]
    fn check_vec_before_drop() -> bool {
        let r = Rc::new(vec![1, black_box(2), 3]);
        core::ptr::eq(Rc::as_ptr(&r), &*r)
    }
    #[inline(never)]
    fn check_array_and_vec_with_weak_make_mut() -> (u32, u32) {
        let arr_bits = {
            let mut r = Rc::new([1, black_box(2), 3]);
            let w = Rc::downgrade(&r);
            let p = w.as_ptr();
            let q = r.as_ptr();
            let before =
                core::ptr::eq(p, &*r) as u32 + 2 * (core::ptr::eq(Rc::as_ptr(&r), &*r) as u32);
            Rc::make_mut(&mut r)[1] += 1;
            before
                + 4 * (!core::ptr::eq(q, r.as_ptr()) as u32)
                + 8 * (core::ptr::eq(p, w.as_ptr()) as u32)
                + 16 * (!core::ptr::eq(p, Rc::as_ptr(&r)) as u32)
                + 32 * (core::ptr::eq(Rc::as_ptr(&r), &*r) as u32)
                + 64 * ((r[1] == 3) as u32)
        };
        let vec_bits = {
            let mut r = Rc::new(vec![1, black_box(2), 3]);
            let w = Rc::downgrade(&r);
            let p = w.as_ptr();
            let q = r.as_ptr();
            let before =
                core::ptr::eq(p, &*r) as u32 + 2 * (core::ptr::eq(Rc::as_ptr(&r), &*r) as u32);
            Rc::make_mut(&mut r)[1] += 1;
            before
                + 4 * (core::ptr::eq(q, r.as_ptr()) as u32)
                + 8 * (core::ptr::eq(p, w.as_ptr()) as u32)
                + 16 * (!core::ptr::eq(p, Rc::as_ptr(&r)) as u32)
                + 32 * (core::ptr::eq(Rc::as_ptr(&r), &*r) as u32)
                + 64 * ((r[1] == 3) as u32)
        };
        (arr_bits, vec_bits)
    }
    assert!(check_fixed_before_drop());
    assert!(check_vec_before_drop());
    assert_eq!(check_array_and_vec_with_weak_make_mut(), (127, 127));

    // 4. Unsizing Rc<[i32; 3]> -> Rc<[i32]> and Rc<T> -> Rc<dyn Trait> in both drop orders
    //    must keep $rp (sized slot) and $tp (unsized tombstone) disjoint and consistent.
    let r1: Rc<[i32; 3]> = Rc::new([1, black_box(2), 3]);
    let p_s1 = Rc::as_ptr(&r1);
    let w_s1 = Rc::downgrade(&r1);
    let r1_sl: Rc<[i32]> = r1.clone();
    let p_sl1 = Rc::as_ptr(&r1_sl);
    let w_sl1 = Rc::downgrade(&r1_sl);
    assert!(core::ptr::eq(p_s1 as *const i32, p_sl1 as *const i32));
    drop(r1_sl);
    drop(r1);
    assert!(core::ptr::eq(w_s1.as_ptr(), p_s1));
    assert!(core::ptr::eq(
        w_sl1.as_ptr() as *const i32,
        p_sl1 as *const i32
    ));
    assert!(core::ptr::eq(
        w_s1.as_ptr() as *const i32,
        w_sl1.as_ptr() as *const i32
    ));

    trait Val {
        fn val(&self) -> i32;
    }
    impl Val for ReadOnlyBoxed {
        fn val(&self) -> i32 {
            self.a + self.b
        }
    }
    let r_dyn_src = Rc::new(ReadOnlyBoxed {
        a: black_box(3),
        b: 4,
    });
    let p_conc = Rc::as_ptr(&r_dyn_src);
    let w_conc = Rc::downgrade(&r_dyn_src);
    let r_dyn: Rc<dyn Val> = r_dyn_src.clone();
    let p_dyn = Rc::as_ptr(&r_dyn);
    let w_dyn = Rc::downgrade(&r_dyn);
    assert_eq!(r_dyn.val(), 7);
    drop(r_dyn);
    drop(r_dyn_src);
    assert!(core::ptr::eq(w_conc.as_ptr(), p_conc));
    assert!(core::ptr::eq(
        w_dyn.as_ptr() as *const (),
        p_dyn as *const ()
    ));
    assert!(core::ptr::eq(
        w_conc.as_ptr() as *const (),
        w_dyn.as_ptr() as *const ()
    ));

    // 5. ZST arrays and non-array ZSTs in Rc: as_ptr, &*r, Weak::as_ptr, and make_mut detach.
    let mut r_z0: Rc<[i32; 0]> = Rc::new([]);
    let p_z0 = Rc::as_ptr(&r_z0);
    assert!(core::ptr::eq(p_z0, &*r_z0));
    let w_z0 = Rc::downgrade(&r_z0);
    assert!(core::ptr::eq(w_z0.as_ptr(), p_z0));
    let _ = Rc::make_mut(&mut r_z0);
    assert!(!core::ptr::eq(Rc::as_ptr(&r_z0), w_z0.as_ptr()));
    assert!(core::ptr::eq(Rc::as_ptr(&r_z0), &*r_z0));

    let mut r_zu: Rc<[(); 3]> = Rc::new([(), (), ()]);
    assert!(core::ptr::eq(Rc::as_ptr(&r_zu), &*r_zu));
    let w_zu = Rc::downgrade(&r_zu);
    let _ = Rc::make_mut(&mut r_zu);
    assert!(!core::ptr::eq(Rc::as_ptr(&r_zu), w_zu.as_ptr()));

    // 6. Rc::make_mut with live Weak on nested inline struct/array and borrowed array (dev crash).
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct NestedArr {
        arr: [i32; 3],
        tag: i32,
    }
    let mut r_nest = Rc::new(NestedArr {
        arr: [1, black_box(2), 3],
        tag: 10,
    });
    let w_nest = Rc::downgrade(&r_nest);
    let p_old_nest = Rc::as_ptr(&r_nest);
    let p_old_inner: *const [i32; 3] = &r_nest.arr;
    Rc::make_mut(&mut r_nest).arr[1] = 99;
    assert!(!core::ptr::eq(Rc::as_ptr(&r_nest), p_old_nest));
    assert!(!core::ptr::eq(&r_nest.arr as *const [i32; 3], p_old_inner));
    assert!(core::ptr::eq(w_nest.as_ptr(), p_old_nest));
    assert_eq!(r_nest.arr, [1, 99, 3]);

    let backing = black_box([10i32, 20, 30]);
    let r_bor: Rc<&[i32; 3]> = Rc::new(&backing);
    let mut r_bor2 = r_bor.clone();
    let m = Rc::make_mut(&mut r_bor2);
    assert_eq!(**m, [10, 20, 30]);
    assert_eq!(**r_bor, [10, 20, 30]);
}
