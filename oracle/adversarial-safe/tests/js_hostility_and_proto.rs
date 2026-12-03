#![forbid(unsafe_code)]
#![allow(non_camel_case_types, non_snake_case, dead_code)]

//! JS-Hostility, Reserved/Object.prototype Identifiers, Prototype-Pollution
//! Resistance, and Adversarial HashMap Collision-Chain Torture Suite.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Debug;
use std::hash::{BuildHasher, Hash, Hasher};
use std::hint::black_box;

/// Struct whose fields intentionally collide with every JS `Object.prototype`,
/// Promise thenable, Mires runtime tag, and JS reserved/special identifier.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct HostileOwnedStruct {
    constructor: String,
    toString: String,
    valueOf: i32,
    hasOwnProperty: bool,
    then: Vec<u32>,
    TAG: u64,
    prototype: Option<String>,
    __proto__: String,
    eval: i64,
    arguments: [u8; 4],
    NaN: u32,
    Infinity: i32,
    undefined: Option<u32>,
    __mires_poison: Option<u32>,
    isPrototypeOf: bool,
    propertyIsEnumerable: bool,
    toLocaleString: String,
}

impl HostileOwnedStruct {
    fn sample(seed: u32) -> Self {
        Self {
            constructor: format!("ctor-{seed}"),
            toString: format!("str-{seed}"),
            valueOf: seed as i32 * 3 - 7,
            hasOwnProperty: seed % 2 == 0,
            then: vec![seed, seed + 1, seed + 2],
            TAG: u64::from(seed) * 1_000_003 + 7,
            prototype: if seed % 3 == 0 {
                None
            } else {
                Some(format!("proto-{seed}"))
            },
            __proto__: format!("__proto__:{seed}"),
            eval: i64::from(seed) * -999,
            arguments: [
                (seed & 0xff) as u8,
                ((seed >> 1) & 0xff) as u8,
                ((seed >> 2) & 0xff) as u8,
                ((seed >> 3) & 0xff) as u8,
            ],
            NaN: seed ^ 0x55AA_55AA,
            Infinity: -(seed as i32),
            undefined: if seed % 2 == 1 { Some(seed * 11) } else { None },
            __mires_poison: None,
            isPrototypeOf: seed % 5 == 0,
            propertyIsEnumerable: seed % 7 == 0,
            toLocaleString: format!("loc-{seed}"),
        }
    }
}

/// Copy-able JS-hostile struct to exercise bitwise/structural `copy_from_slice`,
/// `overwrite`, `swap`, and stack-array copies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct HostileCopyStruct {
    constructor: u32,
    toString: i32,
    valueOf: u16,
    hasOwnProperty: bool,
    then: u8,
    TAG: u32,
    prototype: u32,
    __proto__: i64,
    eval: u32,
    arguments: u32,
    NaN: u32,
    Infinity: i32,
    undefined: u8,
    __mires_poison: u32,
}

/// Structs and enums whose type names themselves are JS-hostile identifiers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct constructor {
    __proto__: u32,
    TAG: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct __proto__ {
    constructor: String,
    then: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct prototype {
    valueOf: i32,
    hasOwnProperty: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct toString {
    eval: u32,
    arguments: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct undefined {
    NaN: u32,
    Infinity: u32,
}

/// Enum whose variant names AND struct-variant field names are JS-hostile.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum HostileEnum {
    constructor,
    toString(String),
    valueOf(i32),
    hasOwnProperty(bool),
    then { then: u32, TAG: String },
    TAG { __proto__: String, prototype: u32 },
    prototype(Vec<u8>),
    __proto__(Option<String>),
    eval(i64),
    arguments(u32, u32),
    NaN,
    Infinity,
    undefined,
}

const HOSTILE_KEYS: &[&str] = &[
    "constructor",
    "toString",
    "valueOf",
    "hasOwnProperty",
    "then",
    "TAG",
    "prototype",
    "__proto__",
    "$b",
    "$o",
    "$l",
    "$p",
    "$m",
    "eval",
    "arguments",
    "NaN",
    "Infinity",
    "undefined",
    "__mires_poison",
    "__defineGetter__",
    "__defineSetter__",
    "__lookupGetter__",
    "__lookupSetter__",
    "isPrototypeOf",
    "propertyIsEnumerable",
    "toLocaleString",
    "toJSON",
    "length",
    "0",
    "-0",
    "",
];

#[test]
fn js_hostile_struct_fields_clone_copy_overwrite_swap_and_debug() {
    let mut a = black_box(HostileOwnedStruct::sample(1));
    let mut b = black_box(HostileOwnedStruct::sample(2));
    assert_ne!(a, b);
    assert_eq!(a.__proto__, "__proto__:1");
    assert_eq!(a.__mires_poison, None);
    assert_eq!(b.__mires_poison, None);

    // Clone & equality
    let a_clone = a.clone();
    assert_eq!(a, a_clone);
    assert_eq!(a_clone.__proto__, "__proto__:1");
    assert_eq!(a_clone.constructor, "ctor-1");
    assert_eq!(a_clone.toString, "str-1");
    assert_eq!(a_clone.then, vec![1, 2, 3]);

    // Swap and in-place overwrite (`__rt.overwrite` / `__rt.copy` paths)
    core::mem::swap(&mut a, &mut b);
    assert_eq!(a, HostileOwnedStruct::sample(2));
    assert_eq!(b, HostileOwnedStruct::sample(1));

    let prev = core::mem::replace(&mut a, HostileOwnedStruct::sample(9));
    assert_eq!(prev, HostileOwnedStruct::sample(2));
    assert_eq!(a, HostileOwnedStruct::sample(9));

    // In-place assignment through `&mut`
    fn overwrite_in_place(dst: &mut HostileOwnedStruct, src: HostileOwnedStruct) {
        *dst = src;
    }
    overwrite_in_place(&mut b, HostileOwnedStruct::sample(17));
    assert_eq!(b.constructor, "ctor-17");
    assert_eq!(b.__proto__, "__proto__:17");
    assert_eq!(b.__mires_poison, None);

    // Struct update syntax
    let updated = HostileOwnedStruct {
        __proto__: String::from("overridden-proto"),
        undefined: Some(777),
        ..a.clone()
    };
    assert_eq!(updated.__proto__, "overridden-proto");
    assert_eq!(updated.constructor, "ctor-9");
    assert_eq!(updated.undefined, Some(777));
    assert_eq!(updated.__mires_poison, None);

    // Debug formatting (must include exact field names & values, zero leaked Object.prototype props!)
    let dbg_str = format!("{updated:?}");
    assert!(
        dbg_str.contains("constructor: \"ctor-9\""),
        "got: {dbg_str}"
    );
    assert!(
        dbg_str.contains("__proto__: \"overridden-proto\""),
        "got: {dbg_str}"
    );
    assert!(dbg_str.contains("__mires_poison: None"), "got: {dbg_str}");
    assert!(
        !dbg_str.contains("12345"),
        "Object.prototype poison leaked into Debug: {dbg_str}"
    );

    // Trait object Debug
    let boxed_dbg: Box<dyn Debug> = Box::new(updated.clone());
    assert_eq!(format!("{boxed_dbg:?}"), dbg_str);

    // Copy struct slice `copy_from_slice` + array overwrite
    let src_arr: [HostileCopyStruct; 4] = core::array::from_fn(|i| HostileCopyStruct {
        constructor: i as u32 + 10,
        toString: -(i as i32),
        valueOf: i as u16 * 5,
        hasOwnProperty: i % 2 == 0,
        then: i as u8,
        TAG: 0x100 + i as u32,
        prototype: 0x200 + i as u32,
        __proto__: -(i as i64) * 1_000_000_007,
        eval: i as u32 * 3,
        arguments: i as u32 * 7,
        NaN: 0xDEAD + i as u32,
        Infinity: i as i32 * 13,
        undefined: (i * 2) as u8,
        __mires_poison: 0,
    });
    let mut dst_arr = [src_arr[0]; 4];
    dst_arr.copy_from_slice(&src_arr);
    assert_eq!(dst_arr, src_arr);
    for (i, item) in dst_arr.iter().enumerate() {
        assert_eq!(item.__proto__, -(i as i64) * 1_000_000_007);
        assert_eq!(item.__mires_poison, 0);
    }

    // Hostile type names themselves
    let t1 = constructor {
        __proto__: 42,
        TAG: "ok",
    };
    let t2 = __proto__ {
        constructor: String::from("c"),
        then: 99,
    };
    let t3 = prototype {
        valueOf: -1,
        hasOwnProperty: true,
    };
    let t4 = toString {
        eval: 1,
        arguments: 2,
    };
    let t5 = undefined {
        NaN: 3,
        Infinity: 4,
    };
    assert!(format!("{t1:?}").contains("constructor"));
    assert!(format!("{t2:?}").contains("__proto__"));
    assert!(format!("{t3:?}").contains("prototype"));
    assert!(format!("{t4:?}").contains("toString"));
    assert!(format!("{t5:?}").contains("undefined"));
}

fn make_hostile_enum_vec() -> Vec<HostileEnum> {
    vec![
        HostileEnum::constructor,
        HostileEnum::toString(String::from("ts")),
        HostileEnum::valueOf(-42),
        HostileEnum::hasOwnProperty(true),
        HostileEnum::then {
            then: 7,
            TAG: String::from("tag-val"),
        },
        HostileEnum::TAG {
            __proto__: String::from("p-val"),
            prototype: 88,
        },
        HostileEnum::prototype(vec![1, 2, 3]),
        HostileEnum::__proto__(Some(String::from("inner-proto"))),
        HostileEnum::eval(987_654_321_098),
        HostileEnum::arguments(11, 22),
        HostileEnum::NaN,
        HostileEnum::Infinity,
        HostileEnum::undefined,
    ]
}

#[test]
fn js_hostile_enum_variants_match_clone_hash_and_debug() {
    let items = make_hostile_enum_vec();
    let snapshot = items.clone();
    assert_eq!(items, snapshot);

    // Replace/overwrite enum locals (unit <-> payload <-> struct variant)
    let mut slot = HostileEnum::constructor;
    let old = core::mem::replace(
        &mut slot,
        HostileEnum::TAG {
            __proto__: String::from("replaced"),
            prototype: 42,
        },
    );
    assert_eq!(old, HostileEnum::constructor);
    assert_eq!(
        slot,
        HostileEnum::TAG {
            __proto__: String::from("replaced"),
            prototype: 42,
        }
    );
    slot = HostileEnum::undefined;
    assert_eq!(slot, HostileEnum::undefined);

    // Pattern match every variant
    let mut labels = Vec::new();
    for item in &items {
        let label = match item {
            HostileEnum::constructor => String::from("constructor"),
            HostileEnum::toString(s) => format!("toString:{s}"),
            HostileEnum::valueOf(n) => format!("valueOf:{n}"),
            HostileEnum::hasOwnProperty(b) => format!("hasOwnProperty:{b}"),
            HostileEnum::then { then, TAG } => format!("then:{then}:{TAG}"),
            HostileEnum::TAG {
                __proto__,
                prototype,
            } => format!("TAG:{__proto__}:{prototype}"),
            HostileEnum::prototype(v) => format!("prototype:{}", v.len()),
            HostileEnum::__proto__(o) => format!("__proto__:{o:?}"),
            HostileEnum::eval(n) => format!("eval:{n}"),
            HostileEnum::arguments(a, b) => format!("arguments:{a},{b}"),
            HostileEnum::NaN => String::from("NaN"),
            HostileEnum::Infinity => String::from("Infinity"),
            HostileEnum::undefined => String::from("undefined"),
        };
        labels.push(label);
    }
    assert_eq!(
        labels,
        vec![
            "constructor",
            "toString:ts",
            "valueOf:-42",
            "hasOwnProperty:true",
            "then:7:tag-val",
            "TAG:p-val:88",
            "prototype:3",
            "__proto__:Some(\"inner-proto\")",
            "eval:987654321098",
            "arguments:11,22",
            "NaN",
            "Infinity",
            "undefined",
        ]
    );

    // Use HostileEnum as HashSet keys
    let set: HashSet<HostileEnum> = items.iter().cloned().collect();
    assert_eq!(set.len(), items.len());
    for item in &items {
        assert!(set.contains(item));
    }

    // Debug output must not contain polluted Object.prototype sentinel
    let dbg_all = format!("{items:?}");
    assert!(
        !dbg_all.contains("12345"),
        "poison leaked into enum Debug: {dbg_all}"
    );
}

#[test]
fn js_hostile_enum_slice_swap_in_place() {
    let mut items = make_hostile_enum_vec();
    let snapshot = items.clone();

    // Swap variants in-place inside Vec<HostileEnum> (unit <-> payload <-> struct variant)
    items.swap(0, 5);
    items.swap(4, 12);
    items.swap(7, 10);
    assert_ne!(items, snapshot);

    // Swap back and verify exact equality
    items.swap(7, 10);
    items.swap(4, 12);
    items.swap(0, 5);
    assert_eq!(items, snapshot);
}

#[test]
fn js_hostile_keys_in_hashmap_btreemap_hashset_btreeset() {
    let mut hm: HashMap<String, usize> = HashMap::new();
    let mut bm: BTreeMap<String, usize> = BTreeMap::new();
    let mut hs: HashSet<String> = HashSet::new();
    let mut bs: BTreeSet<String> = BTreeSet::new();

    // Before inserting anything, NONE of the JS-hostile / Object.prototype keys may exist!
    for &k in HOSTILE_KEYS {
        assert_eq!(hm.get(k), None, "empty HashMap must not contain {k:?}");
        assert!(!hm.contains_key(k));
        assert_eq!(bm.get(k), None, "empty BTreeMap must not contain {k:?}");
        assert!(!hs.contains(k));
        assert!(!bs.contains(k));
    }

    // Insert all hostile keys
    for (idx, &k) in HOSTILE_KEYS.iter().enumerate() {
        assert_eq!(hm.insert(k.to_string(), idx * 10 + 1), None);
        assert_eq!(bm.insert(k.to_string(), idx * 10 + 1), None);
        assert!(hs.insert(k.to_string()));
        assert!(bs.insert(k.to_string()));
    }

    assert_eq!(hm.len(), HOSTILE_KEYS.len());
    assert_eq!(bm.len(), HOSTILE_KEYS.len());
    assert_eq!(hs.len(), HOSTILE_KEYS.len());
    assert_eq!(bs.len(), HOSTILE_KEYS.len());

    // Exact lookup + overwrite via `entry` and `get_mut`
    for (idx, &k) in HOSTILE_KEYS.iter().enumerate() {
        let expected = idx * 10 + 1;
        assert_eq!(hm.get(k), Some(&expected));
        assert_eq!(bm.get(k), Some(&expected));
        *hm.get_mut(k).unwrap() += 1000;
        *bm.entry(k.to_string()).or_insert(0) += 1000;
    }

    // Clone & equality
    let hm_clone = hm.clone();
    let bm_clone = bm.clone();
    assert_eq!(hm, hm_clone);
    assert_eq!(bm, bm_clone);

    // Every single entry iterated matches exact key-value set (no spurious `__mires_poison` keys!)
    let mut hm_sorted: Vec<(String, usize)> = hm.iter().map(|(k, &v)| (k.clone(), v)).collect();
    hm_sorted.sort();
    let bm_vec: Vec<(String, usize)> = bm.iter().map(|(k, &v)| (k.clone(), v)).collect();
    assert_eq!(hm_sorted, bm_vec);

    // Remove every hostile key and confirm complete removal
    for (idx, &k) in HOSTILE_KEYS.iter().enumerate() {
        let expected = idx * 10 + 1001;
        assert_eq!(hm.remove(k), Some(expected));
        assert_eq!(bm.remove(k), Some(expected));
        assert!(hs.remove(k));
        assert!(bs.remove(k));
        assert_eq!(hm.get(k), None);
        assert_eq!(bm.get(k), None);
    }
    assert!(hm.is_empty());
    assert!(bm.is_empty());
    assert!(hs.is_empty());
    assert!(bs.is_empty());
}

/// Custom adversarial `BuildHasher` that maps EVERY key to the exact same 64-bit hash.
#[derive(Clone, Default)]
struct ConstantBuildHasher;

struct ConstantHasher;

impl Hasher for ConstantHasher {
    fn finish(&self) -> u64 {
        0xDEAD_BEEF_CAFE_BABEu64
    }

    fn write(&mut self, _bytes: &[u8]) {}
}

impl BuildHasher for ConstantBuildHasher {
    type Hasher = ConstantHasher;

    fn build_hasher(&self) -> Self::Hasher {
        ConstantHasher
    }
}

#[test]
fn hashmap_constant_hash_250_collision_chain_entry_remove_retain_drain_try_reserve() {
    let mut map: HashMap<u32, String, ConstantBuildHasher> =
        HashMap::with_hasher(ConstantBuildHasher);

    const N: u32 = 256;

    // 1) Insert 256 colliding keys (forcing repeated growth & 256-long collision chains).
    for k in 0..N {
        assert_eq!(map.insert(k, format!("val-{k}")), None);
    }
    assert_eq!(map.len(), N as usize);
    for k in 0..N {
        assert_eq!(
            map.get(&k).map(String::as_str),
            Some(format!("val-{k}").as_str())
        );
    }
    assert_eq!(map.get(&9999), None);

    // 2) Lazy VacantEntry created and dropped WITHOUT inserting must NOT mutate map or corrupt chains.
    for probe in 1000..1040u32 {
        let entry = map.entry(probe);
        assert!(matches!(
            entry,
            std::collections::hash_map::Entry::Vacant(_)
        ));
        drop(entry);
    }
    assert_eq!(map.len(), N as usize);
    for probe in 1000..1040u32 {
        assert_eq!(map.get(&probe), None);
    }
    for k in 0..N {
        assert!(map.contains_key(&k), "key {k} lost after VacantEntry drops");
    }

    // 3) VacantEntry::insert and OccupiedEntry::{get_mut, remove_entry} inside the collision chain.
    map.entry(500)
        .or_insert_with(|| String::from("five-hundred"));
    assert_eq!(map.len(), (N + 1) as usize);
    assert_eq!(map.get(&500).map(String::as_str), Some("five-hundred"));
    match map.entry(500) {
        std::collections::hash_map::Entry::Occupied(mut occ) => {
            assert_eq!(occ.get(), "five-hundred");
            *occ.get_mut() = String::from("updated-500");
            let (k, v) = occ.remove_entry();
            assert_eq!(k, 500);
            assert_eq!(v, "updated-500");
        }
        std::collections::hash_map::Entry::Vacant(_) => panic!("expected occupied entry 500"),
    }
    assert_eq!(map.len(), N as usize);
    assert_eq!(map.get(&500), None);

    // 4) Remove every even key (tombstones / backward-shift deletion across entire collision chain).
    for k in (0..N).step_by(2) {
        assert_eq!(map.remove(&k).as_deref(), Some(format!("val-{k}").as_str()));
    }
    assert_eq!(map.len(), (N / 2) as usize);
    for k in 0..N {
        if k % 2 == 0 {
            assert_eq!(map.get(&k), None, "removed key {k} still visible");
        } else {
            assert_eq!(
                map.get(&k).map(String::as_str),
                Some(format!("val-{k}").as_str()),
                "surviving key {k} lost after even removals"
            );
        }
    }

    // 5) Re-insert half the removed keys + brand new colliding keys into tombstone-heavy table.
    for k in (0..N).step_by(4) {
        assert_eq!(map.insert(k, format!("reinserted-{k}")), None);
    }
    for k in 2000..2040u32 {
        assert_eq!(map.insert(k, format!("extra-{k}")), None);
    }
    assert_eq!(map.len(), (N / 2 + N / 4 + 40) as usize);

    // 6) `retain`: keep only keys divisible by 3.
    map.retain(|&k, v| {
        if k % 3 == 0 {
            v.push_str(":kept");
            true
        } else {
            false
        }
    });
    for (&k, v) in &map {
        assert_eq!(k % 3, 0);
        assert!(v.ends_with(":kept"));
    }
    let retained_count = map.len();
    assert!(retained_count > 50);

    // 7) `try_reserve` on absurd capacities must cleanly return Err without panicking or corrupting map.
    assert!(
        map.try_reserve(usize::MAX).is_err(),
        "try_reserve(usize::MAX) must return Err"
    );
    assert!(
        map.try_reserve(isize::MAX as usize).is_err(),
        "try_reserve(isize::MAX) must return Err"
    );
    assert_eq!(map.len(), retained_count);
    for (&k, v) in &map {
        assert_eq!(k % 3, 0);
        assert!(v.ends_with(":kept"));
    }

    // 8) `drain()` drains exact count, leaves map empty & reusable.
    let drained: Vec<(u32, String)> = map.drain().collect();
    assert_eq!(drained.len(), retained_count);
    assert_eq!(map.len(), 0);
    assert!(map.is_empty());
    assert_eq!(map.iter().count(), 0);

    // Re-populate after drain
    for k in 0..32u32 {
        assert_eq!(map.insert(k, format!("post-drain-{k}")), None);
    }
    assert_eq!(map.len(), 32);
    assert_eq!(map.get(&17).map(String::as_str), Some("post-drain-17"));
}

#[test]
fn js_hostile_thenable_struct_inside_async_coroutine() {
    #[derive(Clone, Debug)]
    struct FakeThenable {
        then: fn(u32) -> u32,
        __proto__: String,
        value: u32,
    }

    fn double(x: u32) -> u32 {
        x * 2
    }

    let fut = async {
        let t = FakeThenable {
            then: double,
            __proto__: String::from("async-proto"),
            value: 21,
        };
        let extra = mires_oracle_adversarial_safe::YieldN::new(2, 10u32).await;
        let res = (t.then)(t.value) + extra;
        (res, t.__proto__)
    };

    let ((res, proto), polls) = mires_oracle_adversarial_safe::drive_to_completion(fut);
    assert_eq!(polls, 3);
    assert_eq!(res, 52);
    assert_eq!(proto, "async-proto");
}
