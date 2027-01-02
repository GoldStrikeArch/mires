// Regression H2: NativeMap lowering must preserve Rust left-to-right argument evaluation order
// and single evaluation across `HashMap::with_capacity`, `HashMap::insert` (including
// `preserve_key` on hit and miss, dead and live results), `HashSet::insert`, `contains`,
// `remove`, `get`, and `reserve`.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::hint::black_box;

#[inline]
fn counted_cap(
    calls: &Cell<usize>,
    log: &RefCell<Vec<&'static str>>,
    tag: &'static str,
    n: usize,
) -> usize {
    calls.set(calls.get() + 1);
    log.borrow_mut().push(tag);
    n
}

#[inline(never)]
fn get_map<'a, K, V>(
    m: &'a mut HashMap<K, V>,
    log: &RefCell<Vec<&'static str>>,
    tag: &'static str,
) -> &'a mut HashMap<K, V> {
    log.borrow_mut().push(tag);
    m
}

#[inline(never)]
fn get_map_ref<'a, K, V>(
    m: &'a HashMap<K, V>,
    log: &RefCell<Vec<&'static str>>,
    tag: &'static str,
) -> &'a HashMap<K, V> {
    log.borrow_mut().push(tag);
    m
}

#[inline(never)]
fn get_set<'a, K>(
    s: &'a mut HashSet<K>,
    log: &RefCell<Vec<&'static str>>,
    tag: &'static str,
) -> &'a mut HashSet<K> {
    log.borrow_mut().push(tag);
    s
}

#[inline(never)]
fn get_set_ref<'a, K>(
    s: &'a HashSet<K>,
    log: &RefCell<Vec<&'static str>>,
    tag: &'static str,
) -> &'a HashSet<K> {
    log.borrow_mut().push(tag);
    s
}

#[inline(never)]
fn make_string_key(log: &RefCell<Vec<&'static str>>, tag: &'static str, s: &str) -> String {
    log.borrow_mut().push(tag);
    String::from(s)
}

#[inline(never)]
fn make_bytes_key(log: &RefCell<Vec<&'static str>>, tag: &'static str, b: &[u8]) -> Vec<u8> {
    log.borrow_mut().push(tag);
    b.to_vec()
}

#[inline(never)]
fn make_val(log: &RefCell<Vec<&'static str>>, tag: &'static str, v: u32) -> u32 {
    log.borrow_mut().push(tag);
    v
}

pub fn show() {
    let cap_calls = Cell::new(0usize);
    let log = RefCell::new(Vec::<&'static str>::new());

    // 1. `HashMap::with_capacity` must evaluate complex capacity expressions exactly once.
    let mut t1_map: HashMap<u32, i32> =
        HashMap::with_capacity(counted_cap(&cap_calls, &log, "cap_t1", black_box(16)));
    t1_map.insert(black_box(1), black_box(100));
    t1_map.insert(black_box(2), black_box(200));

    let mut str_map: HashMap<String, u32> =
        HashMap::with_capacity(counted_cap(&cap_calls, &log, "cap_str", black_box(8)));

    // 2. `HashMap<String, u32>` with `preserve_key` (`keys()` observed):
    //    `recv` -> `key` (once!) -> `val`, on both miss and hit, live and dead results.
    let prev1 = get_map(&mut str_map, &log, "m1").insert(
        make_string_key(&log, "k1", black_box("alpha")),
        make_val(&log, "v1", black_box(10)),
    );
    let prev2 = get_map(&mut str_map, &log, "m2").insert(
        make_string_key(&log, "k2", black_box("alpha")),
        make_val(&log, "v2", black_box(20)),
    );
    // Dead-result inserts (miss + hit) must still evaluate recv, key, val in exact order once.
    let _ = get_map(&mut str_map, &log, "m3").insert(
        make_string_key(&log, "k3", black_box("beta")),
        make_val(&log, "v3", black_box(30)),
    );
    let _ = get_map(&mut str_map, &log, "m4").insert(
        make_string_key(&log, "k4", black_box("beta")),
        make_val(&log, "v4", black_box(40)),
    );

    // Pre-insert length observed inside value expression (`map.insert(k, map.len() as u32)`).
    let len_key = make_string_key(&log, "k_len", black_box("gamma"));
    let pre_len = str_map.len() as u32;
    let prev_gamma = str_map.insert(len_key, pre_len);

    // `get`, `contains_key`, `remove`, `reserve` must evaluate `recv` before `key`/`additional`.
    let got_alpha = get_map_ref(&str_map, &log, "mg")
        .get(&make_string_key(&log, "kg", black_box("alpha")))
        .copied();
    let has_beta = get_map_ref(&str_map, &log, "mh").contains_key(&make_string_key(
        &log,
        "kh",
        black_box("beta"),
    ));
    let rem_beta =
        get_map(&mut str_map, &log, "mr").remove(&make_string_key(&log, "kr", black_box("beta")));
    get_map(&mut str_map, &log, "mres").reserve(counted_cap(
        &cap_calls,
        &log,
        "res_add",
        black_box(24),
    ));

    // Observe preserved `String` keys (sorted for deterministic output).
    let mut str_keys: Vec<String> = str_map.keys().cloned().collect();
    str_keys.sort();

    // 3. `HashMap<Vec<u8>, u32>` (`OwnedU8Vec` with `preserve_key`): miss then hit.
    let mut byte_map: HashMap<Vec<u8>, u32> = HashMap::new();
    let bp1 = get_map(&mut byte_map, &log, "bm1").insert(
        make_bytes_key(&log, "bk1", black_box(b"ab")),
        make_val(&log, "bv1", black_box(1)),
    );
    let bp2 = get_map(&mut byte_map, &log, "bm2").insert(
        make_bytes_key(&log, "bk2", black_box(b"ab")),
        make_val(&log, "bv2", black_box(2)),
    );
    let mut byte_keys: Vec<Vec<u8>> = byte_map.keys().cloned().collect();
    byte_keys.sort();

    // 4. `HashSet<String>` and `HashSet<u32>` `insert`, `contains`, `remove` eval order.
    let mut str_set: HashSet<String> =
        HashSet::with_capacity(counted_cap(&cap_calls, &log, "cap_set", black_box(4)));
    let si1 =
        get_set(&mut str_set, &log, "s1").insert(make_string_key(&log, "sk1", black_box("item")));
    let si2 =
        get_set(&mut str_set, &log, "s2").insert(make_string_key(&log, "sk2", black_box("item")));
    let sh1 = get_set_ref(&str_set, &log, "sh").contains(&make_string_key(
        &log,
        "skh",
        black_box("item"),
    ));
    let sr1 =
        get_set(&mut str_set, &log, "sr").remove(&make_string_key(&log, "skr", black_box("item")));

    let mut int_set: HashSet<u32> = HashSet::new();
    let isi1 = get_set(&mut int_set, &log, "is1").insert(make_val(&log, "ik1", black_box(7)));
    let isi2 = get_set(&mut int_set, &log, "is2").insert(make_val(&log, "ik2", black_box(7)));

    println!(
        "cap_calls={} t1={} prev=({prev1:?},{prev2:?},{prev_gamma:?}) got={got_alpha:?} has={has_beta} rem={rem_beta:?} keys={str_keys:?} bprev=({bp1:?},{bp2:?}) bkeys={byte_keys:?} set=({si1},{si2},{sh1},{sr1},{isi1},{isi2}) log={:?}",
        cap_calls.get(),
        t1_map.get(&1).copied().unwrap_or(0) + t1_map.get(&2).copied().unwrap_or(0),
        log.borrow().as_slice(),
    );
}
