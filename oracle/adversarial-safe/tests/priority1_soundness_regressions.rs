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
