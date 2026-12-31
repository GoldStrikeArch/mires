#!/usr/bin/env node
// Focused standalone combinatorial program generator (Storage × Operations × Observers × Control flow).
//
// Unlike `gen-ast.mjs --mode std`, every generated program exercises ONE primary storage family
// with 2–3 mutations sandwiching a write between reads, ONE observer, and ONE control-flow shape,
// so whole-program fast tiers (rcfree, rc_counted, NativeString/HostUtf16, NativeVec, SoA,
// Tier-1 HashMap, NullNiche, World-2) stay active instead of disqualifying each other.
//
// Every generated file matches `oracle/standalone-diff/cases/*.rs` (`pub fn show()`), so any
// shrunk mismatch drops directly into `oracle/standalone-diff/cases/` without format conversion.
//
// Usage:
//   node scripts/fuzz/gen-standalone.mjs <seed>
//     [--storage <name>] [--op <name>] [--observer <name>] [--cf <name>] [--list]

const STORAGES = [
  "rc_free",
  "rc_counted",
  "rc_weak_cyclic",
  "rc_dst",
  "str_unicode",
  "vec_scalar",
  "vec_soa",
  "vec_nested_arr",
  "cell_vec",
  "map_tier1",
  "map_custom_zst",
  "enum_niche",
  "union_repr_c",
  "dyn_generic",
  "world2_raw",
];

const OPS = ["rw_rw", "take_refill", "shrink_regrow", "clone_diverge"];

const OBSERVERS = [
  "pure",
  "snapshot",
  "drop_log",
  "borrow_view",
  "boundary_call",
  "unwind_catch",
];

const CONTROL_FLOWS = [
  "straight",
  "branch_merge",
  "loop_backedge",
  "loop_labeled_exit",
  "closure_fnmut",
  "match_enum_hop",
];

const argv = process.argv.slice(2);
if (argv.includes("--list")) {
  console.log(JSON.stringify({ STORAGES, OPS, OBSERVERS, CONTROL_FLOWS }, null, 2));
  process.exit(0);
}

const seed = Number(argv[0]);
if (!Number.isInteger(seed) || seed < 0) {
  console.error(
    "usage: gen-standalone.mjs <seed> [--storage <name>] [--op <name>] [--observer <name>] [--cf <name>] [--list]"
  );
  process.exit(2);
}

let storageOpt = null;
let opOpt = null;
let observerOpt = null;
let cfOpt = null;

for (let i = 1; i < argv.length; i += 1) {
  const a = argv[i];
  if (a === "--storage") storageOpt = argv[++i] ?? "";
  else if (a === "--op") opOpt = argv[++i] ?? "";
  else if (a === "--observer") observerOpt = argv[++i] ?? "";
  else if (a === "--cf") cfOpt = argv[++i] ?? "";
  else {
    console.error(`gen-standalone.mjs: unknown option: ${a}`);
    process.exit(2);
  }
}

function validateOpt(name, val, allowed) {
  if (val !== null && !allowed.includes(val)) {
    console.error(`gen-standalone.mjs: invalid --${name} ${JSON.stringify(val)}; expected one of ${allowed.join(", ")}`);
    process.exit(2);
  }
}
validateOpt("storage", storageOpt, STORAGES);
validateOpt("op", opOpt, OPS);
validateOpt("observer", observerOpt, OBSERVERS);
validateOpt("cf", cfOpt, CONTROL_FLOWS);

function mulberry32(state) {
  let a = (state + 0x6d2b79f5) >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const rng = mulberry32((Math.imul(seed + 1, 2654435761) ^ 0x5f3759df) >>> 0);
const int = (min, max) => min + Math.floor(rng() * (max - min + 1));
const pick = (arr) => arr[int(0, arr.length - 1)];
const chance = (p) => rng() < p;

// Deterministic axis selection with coprime strides so even 30 seeds hit every value of every axis.
const storage = storageOpt ?? STORAGES[seed % STORAGES.length];
const op = opOpt ?? OPS[(seed + Math.floor(seed / STORAGES.length) * 3) % OPS.length];
// Keep `pure` / tier-preserving observers frequent while still rotating through all 6 observers.
const observer =
  observerOpt ??
  OBSERVERS[(seed * 5 + Math.floor(seed / STORAGES.length)) % OBSERVERS.length];
const cf =
  cfOpt ??
  CONTROL_FLOWS[(seed * 7 + Math.floor(seed / (STORAGES.length * 2))) % CONTROL_FLOWS.length];

// Seeded constants for this program.
const k0 = int(1, 25);
const k1 = int(2, 31);
const k2 = int(-19, 19) || 7;
const k3 = int(3, 17);
const branchCond = chance(0.5);
const loopTrips = int(3, 5);

// Build storage module: every storage provides a self-contained Rust carrier `State` with:
//   init_state() -> State
//   read_state(s: &State) -> i64
//   mutate_a(s: &mut State, delta: i32) -> i64
//   mutate_b(s: &mut State, delta: i32) -> i64
//   op_take_refill(s: &mut State, delta: i32) -> i64
//   op_shrink_regrow(s: &mut State, delta: i32) -> i64
//   op_clone_diverge(s: &mut State, delta: i32) -> i64
//   observe_borrow(s: &State) -> i64
//   snapshot_state(s: &State) -> i64  (or full Clone snapshot check)
//   unwind_probe(s: &mut State, delta: i32) -> bool
//
// Crucially, each storage avoids introducing ANY unrelated storage/observer primitives that would
// disqualify its own fast representation tier.
function buildStorage(kind) {
  switch (kind) {
    case "rc_free": {
      const f1 = int(1, 50);
      const f2 = int(1, 50);
      return {
        imports: ["use std::hint::black_box;", "use std::rc::Rc;"],
        defs: `#[derive(Clone)]
struct RcNode {
    a: i32,
    b: u32,
    c: i32,
}

#[derive(Clone)]
struct State {
    primary: Rc<RcNode>,
    backup: Rc<RcNode>,
}

fn init_state() -> State {
    let n1 = Rc::new(RcNode { a: black_box(${f1}), b: black_box(${f2}u32), c: black_box(${k0}) });
    let n2 = Rc::clone(&n1);
    State { primary: n1, backup: n2 }
}

fn read_state(s: &State) -> i64 {
    (s.primary.a as i64) * 1000
        + (s.primary.b as i64) * 31
        + (s.primary.c as i64)
        + (s.backup.a as i64) * 7
        + (s.backup.b as i64)
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let old = read_state(s);
    s.primary = Rc::new(RcNode {
        a: s.primary.a.wrapping_add(delta),
        b: s.primary.b.wrapping_add(3),
        c: s.primary.c ^ delta,
    });
    old.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let prev = Rc::clone(&s.primary);
    s.backup = Rc::clone(&s.primary);
    s.primary = Rc::new(RcNode {
        a: prev.a.wrapping_sub(delta),
        b: prev.b.wrapping_mul(2).wrapping_add(1),
        c: prev.c.wrapping_add(delta),
    });
    read_state(s)
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let fresh = Rc::new(RcNode { a: delta, b: 11, c: -delta });
    let prev = std::mem::replace(&mut s.primary, fresh);
    let mid = read_state(s);
    s.backup = prev;
    before.wrapping_mul(3).wrapping_add(mid).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let mut ring = vec![Rc::clone(&s.primary), Rc::clone(&s.backup)];
    ring.truncate(1);
    ring.shrink_to_fit();
    let mid = ring[0].a as i64;
    ring.push(Rc::new(RcNode { a: s.primary.a.wrapping_add(delta), b: 9, c: 2 }));
    s.primary = Rc::clone(&ring[1]);
    s.backup = Rc::clone(&ring[0]);
    before.wrapping_add(mid.wrapping_mul(13)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_after = read_state(&snap);
    let r2 = mutate_b(s, delta.wrapping_add(1));
    r1.wrapping_add(snap_after.wrapping_mul(17)).wrapping_add(r2)
}

fn observe_borrow(s: &State) -> i64 {
    let p: &RcNode = &s.primary;
    let q: &RcNode = &s.backup;
    (p.a as i64).wrapping_mul(19).wrapping_add(q.b as i64).wrapping_add(p.c as i64)
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _copy = Rc::clone(&s.primary);
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("rc_free probe");
    }
    false
}`,
      };
    }

    case "rc_counted": {
      const f1 = int(5, 40);
      return {
        imports: ["use std::hint::black_box;", "use std::rc::Rc;"],
        defs: `#[derive(Clone)]
struct Counted {
    val: i32,
    tag: u32,
}

#[derive(Clone)]
struct State {
    a: Rc<Counted>,
    b: Rc<Counted>,
}

fn init_state() -> State {
    let a = Rc::new(Counted {
        val: black_box(${f1}),
        tag: black_box(${k0}u32),
    });
    let b = Rc::clone(&a);
    State { a, b }
}

fn read_state(s: &State) -> i64 {
    let same = i64::from(Rc::ptr_eq(&s.a, &s.b));
    let sc_a = Rc::strong_count(&s.a) as i64;
    let sc_b = Rc::strong_count(&s.b) as i64;
    (s.a.val as i64) * 100 + (s.b.val as i64) * 10 + (s.a.tag as i64) + same * 7 + sc_a * 3 + sc_b
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    {
        let m = Rc::make_mut(&mut s.a);
        m.val = m.val.wrapping_add(delta);
        m.tag ^= 3;
    }
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    {
        let m = Rc::make_mut(&mut s.b);
        m.val = m.val.wrapping_sub(delta);
        m.tag = m.tag.wrapping_add(5);
    }
    if let Some(m) = Rc::get_mut(&mut s.a) {
        m.tag = m.tag.wrapping_add(1);
    }
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let old_b = std::mem::replace(&mut s.b, Rc::clone(&s.a));
    let tried = Rc::try_unwrap(old_b).ok().map_or(-3i64, |c| c.val as i64);
    let mid = read_state(s);
    Rc::make_mut(&mut s.a).val = s.a.val.wrapping_add(delta);
    before.wrapping_add(tried * 11).wrapping_add(mid).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let ephemeral = Rc::new(Counted { val: delta, tag: 99 });
    let sc = Rc::strong_count(&ephemeral) as i64;
    let unw = Rc::try_unwrap(ephemeral).ok().map_or(0i64, |c| c.val as i64);
    s.b = Rc::clone(&s.a);
    Rc::make_mut(&mut s.a).val = s.a.val.wrapping_add(delta);
    before.wrapping_add(sc * 17 + unw * 23).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_a(&mut snap, delta.wrapping_mul(-1));
    r1.wrapping_add(snap_mid.wrapping_mul(7)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    let ar: &Counted = &s.a;
    let br: &Counted = &s.b;
    (ar.val as i64) * 13 + (br.val as i64) * 5 + (ar.tag as i64)
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let m = Rc::make_mut(&mut s.a);
    m.val = m.val.wrapping_add(delta);
    if black_box(true) {
        panic!("rc_counted probe");
    }
    false
}`,
      };
    }

    case "rc_weak_cyclic": {
      const f1 = int(5, 40);
      return {
        imports: ["use std::hint::black_box;", "use std::rc::{Rc, Weak};"],
        defs: `#[derive(Clone)]
struct Counted {
    val: i32,
    tag: u32,
}

#[derive(Clone)]
struct State {
    a: Rc<Counted>,
    b: Rc<Counted>,
    w: Weak<Counted>,
}

fn init_state() -> State {
    let a = Rc::new_cyclic(|me| Counted {
        val: black_box(${f1}) + (me.strong_count() as i32),
        tag: black_box(${k0}u32),
    });
    let b = Rc::clone(&a);
    let w = Rc::downgrade(&a);
    State { a, b, w }
}

fn read_state(s: &State) -> i64 {
    let up = s.w.upgrade().map_or(-1i64, |u| (u.val as i64) * 5 + (u.tag as i64));
    let same = i64::from(Rc::ptr_eq(&s.a, &s.b));
    let sc = Rc::strong_count(&s.a) as i64;
    let wc = Rc::weak_count(&s.a) as i64;
    (s.a.val as i64) * 100 + (s.b.val as i64) * 10 + up + same * 7 + sc * 3 + wc
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    {
        let m = Rc::make_mut(&mut s.a);
        m.val = m.val.wrapping_add(delta);
        m.tag ^= 3;
    }
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    {
        let m = Rc::make_mut(&mut s.b);
        m.val = m.val.wrapping_sub(delta);
        m.tag = m.tag.wrapping_add(5);
    }
    s.w = Rc::downgrade(&s.a);
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let old_b = std::mem::replace(&mut s.b, Rc::clone(&s.a));
    let tried = Rc::try_unwrap(old_b).ok().map_or(-3i64, |c| c.val as i64);
    let mid = read_state(s);
    Rc::make_mut(&mut s.a).val = s.a.val.wrapping_add(delta);
    before.wrapping_add(tried * 11).wrapping_add(mid).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let ephemeral = Rc::new(Counted { val: delta, tag: 99 });
    s.w = Rc::downgrade(&ephemeral);
    let alive = i64::from(s.w.upgrade().is_some());
    drop(ephemeral);
    let dead = i64::from(s.w.upgrade().is_none());
    s.b = Rc::clone(&s.a);
    Rc::make_mut(&mut s.a).val = s.a.val.wrapping_add(delta);
    before.wrapping_add(alive * 17 + dead * 23).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_a(&mut snap, delta.wrapping_mul(-1));
    r1.wrapping_add(snap_mid.wrapping_mul(7)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    let ar: &Counted = &s.a;
    let br: &Counted = &s.b;
    (ar.val as i64) * 13 + (br.val as i64) * 5 + (ar.tag as i64)
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let m = Rc::make_mut(&mut s.a);
    m.val = m.val.wrapping_add(delta);
    if black_box(true) {
        panic!("rc_weak_cyclic probe");
    }
    false
}`,
      };
    }

    case "rc_dst": {
      const len = int(3, 5);
      const initArr = Array.from({ length: len }, (_, i) => `${int(1, 20) + i}u32`).join(", ");
      return {
        imports: ["use std::hint::black_box;", "use std::rc::Rc;"],
        defs: `#[derive(Clone)]
struct State {
    nums: Rc<[u32]>,
    text: Rc<str>,
    empty: Rc<[u32]>,
}

fn init_state() -> State {
    let arr: Rc<[u32; ${len}]> = Rc::new(black_box([${initArr}]));
    let nums: Rc<[u32]> = arr;
    let empty_arr: Rc<[u32; 0]> = Rc::new([]);
    let empty: Rc<[u32]> = empty_arr;
    let text: Rc<str> = Rc::from(black_box("🪐ö:rc"));
    State { nums, text, empty }
}

fn read_state(s: &State) -> i64 {
    let sum = s.nums.iter().copied().fold(0i64, |a, b| a.wrapping_mul(31).wrapping_add(b as i64));
    let tlen = s.text.len() as i64;
    let tch = s.text.chars().count() as i64;
    let elen = s.empty.len() as i64;
    sum.wrapping_add(tlen * 17).wrapping_add(tch * 13).wrapping_add(elen)
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let mut v: Vec<u32> = s.nums.iter().map(|&x| x.wrapping_add(delta as u32)).collect();
    v.push((delta.unsigned_abs() & 31) + 1);
    s.nums = Rc::from(v.as_slice());
    let next_str = format!("{}:{}", &*s.text, delta);
    s.text = Rc::from(next_str.as_str());
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let sub: &[u32] = if s.nums.len() > 1 { &s.nums[1..] } else { &s.nums[..] };
    let eq_empty = Rc::ptr_eq(&s.empty, &Rc::clone(&s.empty));
    s.nums = Rc::from(sub);
    if delta % 2 == 0 {
        s.text = Rc::from("п:ok");
    }
    before.wrapping_add(i64::from(eq_empty) * 7).wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let prev = std::mem::replace(&mut s.nums, Rc::clone(&s.empty));
    let mid = read_state(s);
    let mut rebuilt: Vec<u32> = prev.iter().copied().collect();
    rebuilt.push(delta as u32);
    s.nums = Rc::from(rebuilt.as_slice());
    before.wrapping_add(mid.wrapping_mul(5)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.nums = Rc::from(&s.nums[..1]);
    let mid = read_state(s);
    s.nums = Rc::from([s.nums[0], delta as u32, 77u32]);
    before.wrapping_add(mid.wrapping_mul(9)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let snap = s.clone();
    let eq_before = Rc::ptr_eq(&snap.nums, &s.nums);
    let r1 = mutate_a(s, delta);
    let eq_after = Rc::ptr_eq(&snap.nums, &s.nums);
    r1.wrapping_add(read_state(&snap).wrapping_mul(3))
        .wrapping_add(i64::from(eq_before) * 11)
        .wrapping_add(i64::from(eq_after) * 19)
}

fn observe_borrow(s: &State) -> i64 {
    let sl: &[u32] = &s.nums;
    let st: &str = &s.text;
    (sl.first().copied().unwrap_or(0) as i64) * 23 + (st.len() as i64)
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("rc_dst probe");
    }
    false
}`,
      };
    }

    case "str_unicode": {
      const seedStr = pick(["🪐ö:α", "hi:п:🚀", "é:中:a", "ab:🪐:п"]);
      const addStr = pick([":ö!", ":🚀", "::п", ":é"]);
      return {
        imports: ["use std::hint::black_box;"],
        defs: `#[derive(Clone)]
struct State {
    s: String,
    tag: String,
}

fn init_state() -> State {
    State {
        s: black_box(String::from(${JSON.stringify(seedStr)})),
        tag: black_box(String::from("k")),
    }
}

#[inline(never)]
fn measure_str(s: &str) -> i64 {
    let bytes = s.len() as i64;
    let chars = s.chars().count() as i64;
    let has = i64::from(s.contains("ö") || s.contains("п") || s.contains("🚀"));
    bytes * 100 + chars * 10 + has
}

fn read_state(st: &State) -> i64 {
    let m1 = measure_str(&st.s);
    let m2 = measure_str(&st.tag);
    let ord = st.s.cmp(&st.tag) as i64;
    let parts = st.s.split(':').count() as i64;
    m1.wrapping_mul(17).wrapping_add(m2).wrapping_add(ord * 3).wrapping_add(parts * 5)
}

fn mutate_a(st: &mut State, delta: i32) -> i64 {
    let before = read_state(st);
    st.s.push_str(${JSON.stringify(addStr)});
    if delta & 1 == 0 {
        st.tag.push('π');
    } else {
        st.tag.push('!');
    }
    before.wrapping_add(read_state(st))
}

fn mutate_b(st: &mut State, delta: i32) -> i64 {
    let before = read_state(st);
    let ch = if delta < 0 { 'ö' } else { '🪐' };
    st.s.push(ch);
    st.tag.push_str(":x");
    before.wrapping_add(read_state(st))
}

fn op_take_refill(st: &mut State, delta: i32) -> i64 {
    let before = read_state(st);
    let taken = std::mem::take(&mut st.s);
    let mid = read_state(st);
    st.s.push_str(&st.tag);
    st.s.push(':');
    st.s.push_str(&taken);
    if delta % 2 == 0 {
        st.s.push('!');
    }
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(st))
}

fn op_shrink_regrow(st: &mut State, delta: i32) -> i64 {
    let before = read_state(st);
    st.s.clear();
    st.s.shrink_to_fit();
    let mid = read_state(st);
    st.s.push_str(if delta >= 0 { "🪐:re" } else { "п:re" });
    st.s.push_str(&st.tag);
    before.wrapping_add(mid.wrapping_mul(11)).wrapping_add(read_state(st))
}

fn op_clone_diverge(st: &mut State, delta: i32) -> i64 {
    let mut snap = st.clone();
    let r1 = mutate_a(st, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(13)).wrapping_add(r2).wrapping_add(read_state(st))
}

fn observe_borrow(st: &State) -> i64 {
    let a: &str = &st.s;
    let b: &str = &st.tag;
    measure_str(a).wrapping_add(i64::from(a.starts_with("🪐")) * 29).wrapping_add(b.len() as i64)
}

fn unwind_probe(st: &mut State, delta: i32) -> bool {
    let _ = mutate_a(st, delta);
    if black_box(true) {
        panic!("str_unicode probe");
    }
    false
}`,
      };
    }

    case "vec_scalar": {
      const elemTy = pick(["u32", "i64", "u8"]);
      const initVals = Array.from({ length: 6 }, (_, i) => `${int(1, 50) + i * 3}${elemTy}`).join(", ");
      return {
        imports: ["use std::hint::black_box;"],
        defs: `#[derive(Clone)]
struct State {
    v: Vec<${elemTy}>,
}

fn init_state() -> State {
    State { v: black_box(vec![${initVals}]) }
}

fn read_state(s: &State) -> i64 {
    let mut h = s.v.len() as i64;
    for &x in &s.v {
        h = h.wrapping_mul(31).wrapping_add(x as i64);
    }
    h
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    if !s.v.is_empty() {
        let idx = (delta.unsigned_abs() as usize) % s.v.len();
        s.v[idx] = s.v[idx].wrapping_add((delta & 15) as ${elemTy});
    }
    s.v.push(((delta & 31) as ${elemTy}).wrapping_add(1));
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    if s.v.len() >= 3 {
        let n = s.v.len();
        s.v.copy_within(1..n - 1, 0);
        s.v.rotate_left(1);
    }
    s.v.push((delta.unsigned_abs() & 63) as ${elemTy});
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let mut old = std::mem::take(&mut s.v);
    let mid = read_state(s);
    old.retain(|&x| (x as i64) % 2 == 0 || (x as i64) > 20);
    s.v.extend_from_slice(&old);
    s.v.push((delta & 31) as ${elemTy});
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let keep = s.v.len().min(2);
    s.v.truncate(keep);
    s.v.shrink_to_fit();
    let mid = read_state(s);
    for i in 0..4i32 {
        s.v.push(((delta.wrapping_add(i * 3)) & 63) as ${elemTy});
    }
    before.wrapping_add(mid.wrapping_mul(13)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    let sl: &[${elemTy}] = &s.v;
    let head = sl.first().copied().unwrap_or(0) as i64;
    let tail = sl.last().copied().unwrap_or(0) as i64;
    head * 19 + tail * 3 + (sl.len() as i64)
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("vec_scalar probe");
    }
    false
}`,
      };
    }

    case "vec_soa": {
      return {
        imports: ["use std::hint::black_box;"],
        defs: `#[derive(Clone, Copy)]
struct FlatRec {
    x: i32,
    y: u32,
    w: f64,
    ok: bool,
}

#[derive(Clone)]
struct State {
    recs: Vec<FlatRec>,
}

fn init_state() -> State {
    let mut recs = Vec::with_capacity(8);
    for i in 0..black_box(5i32) {
        recs.push(FlatRec {
            x: i * 3 + ${k0},
            y: (i as u32) * 2 + 1,
            w: (i as f64) * 0.5,
            ok: i % 2 == 0,
        });
    }
    State { recs }
}

#[inline(never)]
fn soa_checksum(sl: &[FlatRec]) -> i64 {
    let mut acc = sl.len() as i64;
    let mut i = 0usize;
    while i < sl.len() {
        acc = acc
            .wrapping_mul(31)
            .wrapping_add(sl[i].x as i64)
            .wrapping_add(sl[i].y as i64)
            .wrapping_add(sl[i].w.to_bits() as i64)
            .wrapping_add(i64::from(sl[i].ok));
        i += 1;
    }
    acc
}

#[inline(never)]
fn soa_bump(sl: &mut [FlatRec], delta: i32) {
    let mut i = 0usize;
    while i < sl.len() {
        sl[i].x = sl[i].x.wrapping_add(delta).wrapping_add(i as i32);
        sl[i].y = sl[i].y.wrapping_add(1);
        sl[i].w += 0.25;
        sl[i].ok = !sl[i].ok;
        i += 1;
    }
}

fn read_state(s: &State) -> i64 {
    soa_checksum(&s.recs)
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = soa_checksum(&s.recs);
    soa_bump(&mut s.recs, delta);
    s.recs.push(FlatRec { x: delta, y: 7, w: 1.5, ok: true });
    before.wrapping_add(soa_checksum(&s.recs))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = soa_checksum(&s.recs);
    let popped = s.recs.pop().map_or(0i64, |p| p.x as i64);
    soa_bump(&mut s.recs, delta.wrapping_neg());
    before.wrapping_add(popped * 7).wrapping_add(soa_checksum(&s.recs))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = soa_checksum(&s.recs);
    let prev = std::mem::take(&mut s.recs);
    let mid = soa_checksum(&s.recs);
    let mut i = 0usize;
    while i < prev.len() {
        let mut r = prev[i];
        r.x = r.x.wrapping_add(delta);
        s.recs.push(r);
        i += 1;
    }
    before.wrapping_add(mid.wrapping_mul(5)).wrapping_add(soa_checksum(&s.recs))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = soa_checksum(&s.recs);
    s.recs.truncate(2);
    s.recs.shrink_to_fit();
    let mid = soa_checksum(&s.recs);
    s.recs.push(FlatRec { x: delta, y: 3, w: 2.0, ok: false });
    s.recs.push(FlatRec { x: delta + 1, y: 4, w: -1.0, ok: true });
    before.wrapping_add(mid.wrapping_mul(11)).wrapping_add(soa_checksum(&s.recs))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = soa_checksum(&snap.recs);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(9)).wrapping_add(r2).wrapping_add(soa_checksum(&s.recs))
}

fn observe_borrow(s: &State) -> i64 {
    let sub = if s.recs.len() > 2 { &s.recs[1..s.recs.len() - 1] } else { &s.recs[..] };
    soa_checksum(sub)
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    soa_bump(&mut s.recs, delta);
    if black_box(true) {
        panic!("vec_soa probe");
    }
    false
}`,
      };
    }

    case "vec_nested_arr": {
      return {
        imports: ["use std::hint::black_box;"],
        defs: `#[derive(Clone)]
struct State {
    rows: Vec<[u32; 4]>,
    grid: Vec<[[u8; 2]; 2]>,
}

fn init_state() -> State {
    State {
        rows: black_box(vec![[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]),
        grid: black_box(vec![[[1, 2], [3, 4]], [[5, 6], [7, 8]]]),
    }
}

fn read_state(s: &State) -> i64 {
    let mut h = (s.rows.len() as i64) * 100 + (s.grid.len() as i64);
    for row in &s.rows {
        for &v in row {
            h = h.wrapping_mul(31).wrapping_add(v as i64);
        }
    }
    for g in &s.grid {
        for r in g {
            for &b in r {
                h = h.wrapping_mul(17).wrapping_add(b as i64);
            }
        }
    }
    h
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let d = (delta.unsigned_abs() & 31) + 1;
    if !s.rows.is_empty() {
        s.rows[0][2] = s.rows[0][2].wrapping_add(d);
    }
    s.rows.insert(0, [d, d + 1, d + 2, d + 3]);
    s.grid.push([[(d & 15) as u8, 9], [10, (d & 7) as u8]]);
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    if s.rows.len() > 2 {
        s.rows.swap_remove(1);
    }
    if !s.grid.is_empty() {
        s.grid[0][1][0] = s.grid[0][1][0].wrapping_add((delta & 15) as u8);
    }
    s.rows.sort();
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let old = std::mem::take(&mut s.rows);
    let mid = read_state(s);
    let d = delta.unsigned_abs() & 15;
    s.rows.push([d, d + 2, d + 4, d + 6]);
    s.rows.extend(old.into_iter().take(2));
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.rows.truncate(1);
    s.rows.shrink_to_fit();
    s.grid.truncate(1);
    s.grid.shrink_to_fit();
    let mid = read_state(s);
    let d = (delta.unsigned_abs() & 31) + 2;
    s.rows.push([d, 1, 2, 3]);
    s.grid.push([[(d & 7) as u8, 4], [5, 6]]);
    before.wrapping_add(mid.wrapping_mul(11)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    let r0 = s.rows.first().copied().unwrap_or([0; 4]);
    let g0 = s.grid.first().copied().unwrap_or([[0; 2]; 2]);
    (r0[0] as i64) * 13 + (r0[3] as i64) + (g0[1][1] as i64) * 7
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("vec_nested_arr probe");
    }
    false
}`,
      };
    }

    case "cell_vec": {
      return {
        imports: ["use std::cell::Cell;", "use std::hint::black_box;"],
        defs: `struct State {
    nums: Cell<Vec<u32>>,
    label: Cell<String>,
}

impl Clone for State {
    fn clone(&self) -> Self {
        let v = self.nums.take();
        let vc = v.clone();
        self.nums.set(v);
        let s = self.label.take();
        let sc = s.clone();
        self.label.set(s);
        State {
            nums: Cell::new(vc),
            label: Cell::new(sc),
        }
    }
}

fn init_state() -> State {
    State {
        nums: Cell::new(black_box(vec![${k0}u32, ${k1}u32, 9, 14])),
        label: Cell::new(black_box(String::from("cell:ö"))),
    }
}

fn read_state(s: &State) -> i64 {
    let v = s.nums.take();
    let mut h = v.len() as i64;
    for &x in &v {
        h = h.wrapping_mul(31).wrapping_add(x as i64);
    }
    s.nums.set(v);
    let txt = s.label.take();
    h = h.wrapping_mul(17).wrapping_add(txt.len() as i64).wrapping_add(txt.chars().count() as i64);
    s.label.set(txt);
    h
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let mut v = s.nums.take();
    v.push((delta.unsigned_abs() & 31) + 1);
    if !v.is_empty() {
        v[0] = v[0].wrapping_add(2);
    }
    let old = s.nums.replace(v);
    let empty_len = old.len() as i64;
    let mut txt = s.label.take();
    txt.push_str(":a");
    s.label.set(txt);
    before.wrapping_add(empty_len * 9).wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let v = s.nums.get_mut();
    if v.len() > 2 {
        v.remove(1);
    }
    v.push((delta.unsigned_abs() & 15) + 5);
    s.label.get_mut().push('!');
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let prev = s.nums.take();
    let mid = read_state(s);
    let mut next = vec![(delta.unsigned_abs() & 31) + 3];
    next.extend(prev);
    s.nums.set(next);
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let mut v = s.nums.take();
    v.truncate(1);
    v.shrink_to_fit();
    s.nums.set(v);
    let mid = read_state(s);
    let mut v2 = s.nums.take();
    v2.push((delta.unsigned_abs() & 63) + 10);
    s.nums.set(v2);
    before.wrapping_add(mid.wrapping_mul(13)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    // Shared &State mutation through Cell::take/set (interior mutability!).
    let mut v = s.nums.take();
    let head = v.first().copied().unwrap_or(0) as i64;
    if !v.is_empty() {
        v[0] = v[0].wrapping_add(0);
    }
    let len = v.len() as i64;
    s.nums.set(v);
    head * 19 + len
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("cell_vec probe");
    }
    false
}`,
      };
    }

    case "map_tier1": {
      return {
        imports: ["use std::collections::HashMap;", "use std::hint::black_box;"],
        defs: `#[derive(Clone)]
struct State {
    m: HashMap<u32, i32>,
}

fn init_state() -> State {
    let mut m = HashMap::new();
    for i in 0..black_box(5u32) {
        m.insert(i, (i as i32) * 3 + ${k0});
    }
    State { m }
}

fn read_state(s: &State) -> i64 {
    // Order-independent digest over HashMap entries.
    let mut sum = s.m.len() as i64;
    let mut xor = 0i64;
    for (&k, &v) in &s.m {
        let term = (k as i64).wrapping_mul(1009).wrapping_add(v as i64);
        sum = sum.wrapping_add(term);
        xor ^= term.rotate_left((k & 15) as u32);
    }
    let probe = s.m.get(&2).copied().unwrap_or(-7) as i64;
    sum.wrapping_mul(31).wrapping_add(xor).wrapping_add(probe * 13)
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let k = (delta.unsigned_abs() % 7) as u32;
    *s.m.entry(k).or_insert(0) += delta;
    if let Some(v) = s.m.get_mut(&2) {
        *v = v.wrapping_add(5);
    }
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let k = ((delta.unsigned_abs() + 1) % 6) as u32;
    s.m.remove(&k);
    s.m.insert(k + 10, delta * 2);
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let old = std::mem::take(&mut s.m);
    let mid = read_state(s);
    for (k, v) in old {
        if (k & 1) == 0 {
            s.m.insert(k, v.wrapping_add(delta));
        }
    }
    s.m.insert(99, delta);
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.m.retain(|&k, _| k < 2);
    s.m.shrink_to_fit();
    let mid = read_state(s);
    s.m.insert(2, delta.wrapping_add(11));
    s.m.insert(8, delta.wrapping_sub(3));
    before.wrapping_add(mid.wrapping_mul(11)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    let g0 = s.m.get(&0).copied().unwrap_or(-1) as i64;
    let g2 = s.m.get(&2).copied().unwrap_or(-1) as i64;
    g0 * 17 + g2 * 23 + (s.m.len() as i64)
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("map_tier1 probe");
    }
    false
}`,
      };
    }

    case "map_custom_zst": {
      return {
        imports: [
          "use std::collections::{BTreeMap, HashMap};",
          "use std::hash::{Hash, Hasher};",
          "use std::hint::black_box;",
        ],
        defs: `#[derive(Clone, Debug)]
struct ModKey(u32);
impl PartialEq for ModKey {
    fn eq(&self, o: &Self) -> bool { self.0 % 4 == o.0 % 4 }
}
impl Eq for ModKey {}
impl Hash for ModKey {
    fn hash<H: Hasher>(&self, h: &mut H) { (self.0 % 4).hash(h); }
}

#[derive(Clone)]
struct State {
    hm_zst: HashMap<(), i64>,
    bm_zst: BTreeMap<(), i64>,
    custom: HashMap<ModKey, i32>,
}

fn init_state() -> State {
    let mut hm_zst = HashMap::new();
    let mut bm_zst = BTreeMap::new();
    hm_zst.insert((), black_box(${k0}i64));
    bm_zst.insert((), black_box(${k0}i64));
    let mut custom = HashMap::new();
    for i in 0..black_box(8u32) {
        *custom.entry(ModKey(i)).or_insert(0) += i as i32;
    }
    State { hm_zst, bm_zst, custom }
}

fn read_state(s: &State) -> i64 {
    let hz = s.hm_zst.get(&()).copied().unwrap_or(-9);
    let bz = s.bm_zst.get(&()).copied().unwrap_or(-9);
    let mut csum = s.custom.len() as i64;
    for (k, &v) in &s.custom {
        csum = csum.wrapping_add(((k.0 % 4) as i64) * 100 + (v as i64));
    }
    hz.wrapping_mul(31).wrapping_add(bz * 17).wrapping_add(csum)
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    *s.hm_zst.entry(()).or_insert(0) += delta as i64;
    *s.bm_zst.entry(()).or_insert(0) += delta as i64;
    *s.custom.entry(ModKey(delta.unsigned_abs())).or_insert(0) += delta;
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    if delta % 2 == 0 {
        s.hm_zst.remove(&());
        s.bm_zst.remove(&());
    } else {
        s.hm_zst.insert((), delta as i64);
        s.bm_zst.insert((), delta as i64);
    }
    s.custom.remove(&ModKey(1));
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let old_b = std::mem::take(&mut s.bm_zst);
    let old_h = std::mem::take(&mut s.hm_zst);
    let mid = read_state(s);
    let v = old_b.get(&()).copied().unwrap_or(0) + old_h.get(&()).copied().unwrap_or(0) + delta as i64;
    s.bm_zst.insert((), v);
    s.hm_zst.insert((), v);
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.custom.retain(|k, _| k.0 % 2 == 0);
    s.custom.shrink_to_fit();
    let mid = read_state(s);
    s.custom.insert(ModKey(5), delta + 10);
    before.wrapping_add(mid.wrapping_mul(11)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    let eq = i64::from(s.hm_zst.get(&()) == s.bm_zst.get(&()));
    let c = s.custom.get(&ModKey(6)).copied().unwrap_or(-1) as i64;
    eq * 37 + c
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("map_custom_zst probe");
    }
    false
}`,
      };
    }

    case "enum_niche": {
      return {
        imports: ["use std::hint::black_box;"],
        defs: `#[derive(Clone)]
struct Inner {
    id: u32,
    val: i32,
}

#[derive(Clone)]
struct State {
    opt: Option<Box<Inner>>,
    nested: Option<Option<u32>>,
    res: Result<u32, i32>,
}

fn init_state() -> State {
    State {
        opt: black_box(Some(Box::new(Inner { id: ${k0}u32, val: ${k1} }))),
        nested: black_box(Some(Some(${k3}u32))),
        res: black_box(Ok(${k0}u32)),
    }
}

fn read_state(s: &State) -> i64 {
    let a = s.opt.as_ref().map_or(-1i64, |b| (b.id as i64) * 100 + (b.val as i64));
    let b = match s.nested {
        None => -2i64,
        Some(None) => -1,
        Some(Some(v)) => v as i64,
    };
    let c = match s.res {
        Ok(v) => v as i64,
        Err(e) => (e as i64) * 3 - 500,
    };
    a.wrapping_mul(31).wrapping_add(b * 17).wrapping_add(c)
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    if let Some(p) = s.opt.as_mut_slice().first_mut() {
        p.val = p.val.wrapping_add(delta);
    } else {
        s.opt = Some(Box::new(Inner { id: 1, val: delta }));
    }
    s.nested = match s.nested {
        None => Some(None),
        Some(None) => Some(Some(delta.unsigned_abs())),
        Some(Some(v)) => Some(Some(v.wrapping_add(3))),
    };
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.res = if delta % 2 == 0 {
        Err(delta)
    } else {
        Ok(delta.unsigned_abs() + 4)
    };
    if delta < 0 {
        s.nested = None;
    }
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let prev = s.opt.take();
    let mid = read_state(s);
    s.opt = Some(Box::new(Inner {
        id: prev.as_ref().map_or(7, |p| p.id + 1),
        val: delta,
    }));
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.opt = None;
    s.nested = Some(None);
    let mid = read_state(s);
    s.opt = Some(Box::new(Inner { id: 9, val: delta.wrapping_mul(2) }));
    s.nested = Some(Some(delta.unsigned_abs() + 1));
    before.wrapping_add(mid.wrapping_mul(13)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    let sl = s.opt.as_slice();
    let n = sl.len() as i64;
    let v = sl.first().map_or(-5i64, |b| b.val as i64);
    n * 29 + v
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("enum_niche probe");
    }
    false
}`,
      };
    }

    case "union_repr_c": {
      return {
        imports: ["use std::hint::black_box;"],
        defs: `#[repr(C)]
#[derive(Clone, Copy)]
struct Head {
    tag: u32,
    val: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Outer {
    head: Head,
    extra: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union SlotUnion {
    pair: [u32; 2],
    wide: u64,
}

#[derive(Clone)]
struct State {
    outer: Outer,
    u: SlotUnion,
    u_is_wide: bool,
}

fn init_state() -> State {
    State {
        outer: black_box(Outer {
            head: Head { tag: ${k0}u32, val: ${k1} },
            extra: ${k3}u32,
        }),
        u: SlotUnion { pair: [black_box(${k0}u32), black_box(${k3}u32)] },
        u_is_wide: false,
    }
}

fn read_state(s: &State) -> i64 {
    // SAFETY: Outer is #[repr(C)] with Head at offset 0.
    let head_ref: &Head = unsafe { &*((&s.outer as *const Outer) as *const Head) };
    // SAFETY: Both fields of SlotUnion are initialized 8-byte POD values regardless of active field.
    let u_val: i64 = unsafe {
        let w = (s.u.wide as i64) ^ ((s.u.wide >> 32) as i64);
        let p = (s.u.pair[0] as i64).wrapping_mul(31).wrapping_add(s.u.pair[1] as i64);
        if s.u_is_wide { w.wrapping_add(p) } else { p.wrapping_add(w) }
    };
    (head_ref.tag as i64).wrapping_mul(100).wrapping_add((head_ref.val as i64).wrapping_mul(7)).wrapping_add(s.outer.extra as i64).wrapping_add(u_val)
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    // SAFETY: Outer is #[repr(C)] with Head at offset 0; exclusive &mut borrow.
    unsafe {
        let hp: &mut Head = &mut *((&mut s.outer as *mut Outer) as *mut Head);
        hp.val = hp.val.wrapping_add(delta);
        hp.tag = hp.tag.wrapping_add(1);
    }
    // In-place union field overwrite on both struct field and local union (punning roundtrip).
    s.u.wide = (((delta.unsigned_abs() as u64) + 1) << 32) | (s.outer.extra as u64);
    s.u_is_wide = true;
    let mut lu = SlotUnion { pair: [s.outer.head.tag, s.outer.extra] };
    lu.wide = (((s.outer.extra as u64) + 3) << 32) | (s.outer.head.tag as u64);
    // SAFETY: Both pair and wide are 8-byte POD fields.
    let loc_pun = unsafe { (lu.wide as i64) ^ ((lu.pair[1] as i64).wrapping_mul(17)) };
    before.wrapping_add(read_state(s)).wrapping_add(loc_pun)
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.outer.extra = s.outer.extra.wrapping_add(delta.unsigned_abs() + 2);
    s.u.pair = [s.outer.head.tag, s.outer.extra];
    s.u_is_wide = false;
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let prev = std::mem::replace(
        &mut s.outer,
        Outer { head: Head { tag: 0, val: delta }, extra: 1 },
    );
    let mid = read_state(s);
    s.outer.head.val = s.outer.head.val.wrapping_add(prev.head.val);
    s.u.pair = [prev.extra, s.outer.head.tag];
    s.u_is_wide = false;
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.u.pair = [0, 0];
    s.u_is_wide = false;
    let mid = read_state(s);
    s.u.wide = 0x0001_0000_0000u64 | (delta.unsigned_abs() as u64);
    s.u_is_wide = true;
    before.wrapping_add(mid.wrapping_mul(11)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    // SAFETY: Head is field 0 of #[repr(C)] Outer.
    let hp: &Head = unsafe { &*((&s.outer as *const Outer) as *const Head) };
    (hp.tag as i64) * 19 + (hp.val as i64)
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("union_repr_c probe");
    }
    false
}`,
      };
    }

    case "dyn_generic": {
      return {
        imports: ["use std::hint::black_box;", "use std::pin::Pin;"],
        defs: `trait Eval<T> {
    fn eval(&self, x: T) -> i64;
    fn bump(&mut self, delta: T);
    fn clone_box(&self) -> Box<dyn Eval<T>>;
}

#[derive(Clone)]
struct Linear {
    slope: i32,
    bias: i32,
}

impl Eval<i32> for Linear {
    fn eval(&self, x: i32) -> i64 {
        (self.slope as i64).wrapping_mul(x as i64).wrapping_add(self.bias as i64)
    }
    fn bump(&mut self, delta: i32) {
        self.bias = self.bias.wrapping_add(delta);
    }
    fn clone_box(&self) -> Box<dyn Eval<i32>> {
        Box::new(self.clone())
    }
}

#[derive(Clone)]
struct XorMix {
    mask: i32,
    acc: i32,
}

impl Eval<i32> for XorMix {
    fn eval(&self, x: i32) -> i64 {
        ((x ^ self.mask) as i64).wrapping_add(self.acc as i64)
    }
    fn bump(&mut self, delta: i32) {
        self.acc = self.acc.wrapping_add(delta.wrapping_mul(3));
        self.mask ^= delta;
    }
    fn clone_box(&self) -> Box<dyn Eval<i32>> {
        Box::new(self.clone())
    }
}

struct State {
    a: Box<dyn Eval<i32>>,
    b: Pin<Box<dyn Eval<i32>>>,
}

impl Clone for State {
    fn clone(&self) -> Self {
        State {
            a: self.a.clone_box(),
            b: Pin::from(self.b.as_ref().clone_box()),
        }
    }
}

fn init_state() -> State {
    let a: Box<dyn Eval<i32>> = Box::new(Linear { slope: black_box(${k0}), bias: black_box(${k1}) });
    let b: Pin<Box<dyn Eval<i32>>> = Pin::from(Box::new(XorMix { mask: black_box(${k3}), acc: 5 }) as Box<dyn Eval<i32>>);
    State { a, b }
}

fn read_state(s: &State) -> i64 {
    s.a.eval(black_box(7)).wrapping_mul(31).wrapping_add(s.b.eval(black_box(11)))
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.a.bump(delta);
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.a = Box::new(XorMix { mask: delta, acc: (before & 255) as i32 });
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let old = std::mem::replace(&mut s.a, Box::new(Linear { slope: 2, bias: delta }));
    let mid = read_state(s);
    let old_v = old.eval(3);
    s.a.bump(delta);
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(old_v).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let mut items: Vec<Box<dyn Eval<i32>>> = vec![s.a.clone_box(), s.b.as_ref().clone_box()];
    items.truncate(1);
    items.shrink_to_fit();
    let mid = items[0].eval(5);
    items.push(Box::new(Linear { slope: 3, bias: delta }));
    s.a = items.pop().unwrap();
    before.wrapping_add(mid.wrapping_mul(11)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    let pair: [&dyn Eval<i32>; 2] = [&*s.a, &*s.b];
    pair[0].eval(1).wrapping_add(pair[1].eval(2))
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    s.a.bump(delta);
    if black_box(true) {
        panic!("dyn_generic probe");
    }
    false
}`,
      };
    }

    case "world2_raw": {
      return {
        imports: [
          "use std::alloc::{alloc, dealloc, realloc, Layout};",
          "use std::hint::black_box;",
        ],
        defs: `struct RawBuf {
    ptr: *mut u32,
    len: usize,
}

impl RawBuf {
    fn new(len: usize, seed: u32) -> Self {
        assert!(len > 0);
        let layout = Layout::array::<u32>(len).unwrap();
        // SAFETY: non-zero layout, every element initialized immediately.
        unsafe {
            let ptr = alloc(layout) as *mut u32;
            assert!(!ptr.is_null());
            for i in 0..len {
                ptr.add(i).write(seed.wrapping_add((i as u32) * 3));
            }
            RawBuf { ptr, len }
        }
    }

    fn grow_push(&mut self, val: u32) {
        let old_layout = Layout::array::<u32>(self.len).unwrap();
        let new_len = self.len + 1;
        let new_layout = Layout::array::<u32>(new_len).unwrap();
        // SAFETY: allocated with old_layout, new_layout has matching align and > 0 size.
        unsafe {
            let p = realloc(self.ptr as *mut u8, old_layout, new_layout.size()) as *mut u32;
            assert!(!p.is_null());
            p.add(self.len).write(val);
            self.ptr = p;
            self.len = new_len;
        }
    }

    fn as_slice(&self) -> &[u32] {
        // SAFETY: self.ptr owns self.len initialized u32 values.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u32] {
        // SAFETY: exclusive &mut self.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Clone for RawBuf {
    fn clone(&self) -> Self {
        let mut out = RawBuf::new(self.len, 0);
        out.as_mut_slice().copy_from_slice(self.as_slice());
        out
    }
}

impl Drop for RawBuf {
    fn drop(&mut self) {
        let layout = Layout::array::<u32>(self.len).unwrap();
        // SAFETY: matches alloc/realloc layout.
        unsafe { dealloc(self.ptr as *mut u8, layout) };
    }
}

#[derive(Clone)]
struct State {
    raw: RawBuf,
    w1: Vec<u32>,
}

fn init_state() -> State {
    State {
        raw: RawBuf::new(black_box(4), black_box(${k0}u32)),
        w1: vec![black_box(${k1}u32), 7, 11],
    }
}

fn read_state(s: &State) -> i64 {
    let mut h = (s.raw.len as i64) * 100 + (s.w1.len() as i64);
    for &x in s.raw.as_slice() {
        h = h.wrapping_mul(31).wrapping_add(x as i64);
    }
    for &y in &s.w1 {
        h = h.wrapping_mul(17).wrapping_add(y as i64);
    }
    h
}

fn mutate_a(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let d = delta.unsigned_abs() + 1;
    s.raw.as_mut_slice()[0] = s.raw.as_slice()[0].wrapping_add(d);
    s.raw.grow_push(d * 2);
    s.w1.push(s.raw.as_slice()[0]);
    before.wrapping_add(read_state(s))
}

fn mutate_b(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let sl = s.raw.as_mut_slice();
    let last = sl.len() - 1;
    sl[last] = sl[last].wrapping_add(delta.unsigned_abs());
    if !s.w1.is_empty() {
        s.w1[0] = s.w1[0].wrapping_add(3);
    }
    before.wrapping_add(read_state(s))
}

fn op_take_refill(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    let old = std::mem::replace(&mut s.raw, RawBuf::new(2, delta.unsigned_abs()));
    let mid = read_state(s);
    s.w1.push(old.as_slice()[0]);
    before.wrapping_add(mid.wrapping_mul(7)).wrapping_add(read_state(s))
}

fn op_shrink_regrow(s: &mut State, delta: i32) -> i64 {
    let before = read_state(s);
    s.raw = RawBuf::new(2, 1);
    let mid = read_state(s);
    s.raw.grow_push(delta.unsigned_abs() + 5);
    s.raw.grow_push(delta.unsigned_abs() + 9);
    before.wrapping_add(mid.wrapping_mul(11)).wrapping_add(read_state(s))
}

fn op_clone_diverge(s: &mut State, delta: i32) -> i64 {
    let mut snap = s.clone();
    let r1 = mutate_a(s, delta);
    let snap_mid = read_state(&snap);
    let r2 = mutate_b(&mut snap, delta);
    r1.wrapping_add(snap_mid.wrapping_mul(5)).wrapping_add(r2).wrapping_add(read_state(s))
}

fn observe_borrow(s: &State) -> i64 {
    // SAFETY: u32 slice reinterpreted as u8 slice of valid initialized bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(s.raw.ptr as *const u8, s.raw.len * std::mem::size_of::<u32>())
    };
    bytes.iter().fold(0i64, |a, &b| a.wrapping_add(b as i64))
}

fn unwind_probe(s: &mut State, delta: i32) -> bool {
    let _ = mutate_a(s, delta);
    if black_box(true) {
        panic!("world2_raw probe");
    }
    false
}`,
      };
    }

    default:
      throw new Error(`unhandled storage: ${kind}`);
  }
}

const st = buildStorage(storage);

// Compose the primary operation block (always sandwiches a write between reads!).
function emitOpBody(stateIdent, deltaExpr) {
  switch (op) {
    case "rw_rw":
      return `{
        let r1 = read_state(&${stateIdent});
        let m1 = mutate_a(&mut ${stateIdent}, ${deltaExpr});
        let r2 = read_state(&${stateIdent});
        let m2 = mutate_b(&mut ${stateIdent}, (${deltaExpr}).wrapping_add(1));
        let r3 = read_state(&${stateIdent});
        r1.wrapping_mul(3).wrapping_add(m1).wrapping_add(r2.wrapping_mul(5)).wrapping_add(m2).wrapping_add(r3)
    }`;
    case "take_refill":
      return `{
        let r1 = read_state(&${stateIdent});
        let m1 = op_take_refill(&mut ${stateIdent}, ${deltaExpr});
        let r2 = read_state(&${stateIdent});
        let m2 = mutate_a(&mut ${stateIdent}, (${deltaExpr}).wrapping_sub(2));
        let r3 = read_state(&${stateIdent});
        r1.wrapping_mul(5).wrapping_add(m1).wrapping_add(r2.wrapping_mul(3)).wrapping_add(m2).wrapping_add(r3)
    }`;
    case "shrink_regrow":
      return `{
        let r1 = read_state(&${stateIdent});
        let m1 = op_shrink_regrow(&mut ${stateIdent}, ${deltaExpr});
        let r2 = read_state(&${stateIdent});
        let m2 = mutate_b(&mut ${stateIdent}, (${deltaExpr}).wrapping_add(3));
        let r3 = read_state(&${stateIdent});
        r1.wrapping_mul(7).wrapping_add(m1).wrapping_add(r2.wrapping_mul(5)).wrapping_add(m2).wrapping_add(r3)
    }`;
    case "clone_diverge":
      return `{
        let r1 = read_state(&${stateIdent});
        let m1 = op_clone_diverge(&mut ${stateIdent}, ${deltaExpr});
        let r2 = read_state(&${stateIdent});
        r1.wrapping_mul(11).wrapping_add(m1).wrapping_add(r2.wrapping_mul(3))
    }`;
    default:
      throw new Error(`unhandled op: ${op}`);
  }
}

// Compose observer infrastructure and observation calls.
let extraImports = [];
let observerDefs = "";
let observerInit = "";
let observerMid = "";
let observerFinal = "0i64";
const headerDirectives = [];

if (observer === "drop_log") {
  extraImports.push("use std::cell::RefCell;");
  observerDefs = `thread_local! {
    static DROP_LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct ObsGuard(u32);
impl Drop for ObsGuard {
    fn drop(&mut self) {
        DROP_LOG.with(|l| l.borrow_mut().push(self.0));
    }
}`;
  observerInit = `    DROP_LOG.with(|l| l.borrow_mut().clear());
    let _obs_outer = ObsGuard(1);`;
  observerMid = `    {
        let _obs_mid = ObsGuard(2);
        let _mid_read = read_state(&state);
    }`;
  observerFinal = `DROP_LOG.with(|l| {
        let mut h = l.borrow().len() as i64;
        for &id in l.borrow().iter() {
            h = h.wrapping_mul(31).wrapping_add(id as i64);
        }
        h
    })`;
} else if (observer === "snapshot") {
  observerInit = `    let obs_snap = state.clone();
    let obs_snap_before = read_state(&obs_snap);`;
  observerMid = `    let obs_snap_mid = read_state(&obs_snap);`;
  observerFinal = `obs_snap_before.wrapping_mul(13).wrapping_add(obs_snap_mid.wrapping_mul(7)).wrapping_add(read_state(&obs_snap))`;
} else if (observer === "borrow_view") {
  observerInit = `    let obs_b0 = observe_borrow(&state);`;
  observerMid = `    let obs_b1 = observe_borrow(&state);`;
  observerFinal = `obs_b0.wrapping_mul(17).wrapping_add(obs_b1.wrapping_mul(7)).wrapping_add(observe_borrow(&state))`;
} else if (observer === "boundary_call") {
  observerDefs = `#[inline(never)]
fn boundary_read(s: &State) -> i64 {
    read_state(black_box(s))
}

#[inline(never)]
fn boundary_step(s: &mut State, delta: i32) -> i64 {
    let a = boundary_read(s);
    let b = mutate_a(s, black_box(delta));
    let c = boundary_read(s);
    a.wrapping_add(b).wrapping_add(c)
}`;
  observerInit = `    let obs_bc0 = boundary_read(&state);`;
  observerMid = `    let obs_bc1 = boundary_step(&mut state, black_box(${k2}));`;
  observerFinal = `obs_bc0.wrapping_mul(19).wrapping_add(obs_bc1).wrapping_add(boundary_read(&state))`;
} else if (observer === "unwind_catch") {
  headerDirectives.push("// panic: unwind");
  extraImports.push("use std::panic::{catch_unwind, AssertUnwindSafe};");
  observerInit = `    let obs_pre_unwind = read_state(&state);`;
  observerMid = `    let obs_unwound = catch_unwind(AssertUnwindSafe(|| {
        unwind_probe(&mut state, black_box(${k2}))
    })).is_err();`;
  observerFinal = `obs_pre_unwind.wrapping_mul(23).wrapping_add(i64::from(obs_unwound) * 97).wrapping_add(read_state(&state))`;
}

// Compose control-flow body executing the operation(s) on `state`.
function emitControlFlowBody() {
  switch (cf) {
    case "straight":
      return `    let cf_res = ${emitOpBody("state", `black_box(${k2}i32)`)};`;
    case "branch_merge":
      return `    let cf_res = if black_box(${branchCond}) {
        ${emitOpBody("state", `black_box(${k2}i32)`)}
    } else {
        ${emitOpBody("state", `black_box(${-k2}i32)`)}
    };
    let cf_res = cf_res.wrapping_add(read_state(&state));`;
    case "loop_backedge":
      return `    let mut cf_res = 0i64;
    for step in 0..black_box(${loopTrips}i32) {
        let iter_val = ${emitOpBody("state", `step.wrapping_add(${k2}i32)`)};
        cf_res = cf_res.wrapping_mul(13).wrapping_add(iter_val);
    }`;
    case "loop_labeled_exit":
      return `    let mut step = 0i32;
    let cf_res = 'outer: loop {
        if step == 1 {
            let _ = mutate_a(&mut state, black_box(step));
            step += 1;
            continue 'outer;
        }
        let iter_val = ${emitOpBody("state", `step.wrapping_add(${k2}i32)`)};
        step += 1;
        if step >= black_box(${loopTrips}i32) {
            break 'outer iter_val.wrapping_add(read_state(&state));
        }
    };`;
    case "closure_fnmut":
      return `    let mut acc = 0i64;
    let mut run = |delta: i32| -> i64 {
        let v = ${emitOpBody("state", "delta")};
        acc = acc.wrapping_mul(7).wrapping_add(v);
        acc
    };
    let c1 = run(black_box(${k2}i32));
    let c2 = run(black_box(${k2 + 3}i32));
    let cf_res = c1.wrapping_add(c2);`;
    case "match_enum_hop":
      return `    enum Phase {
        Cold(State),
        Hot(State, i64),
    }
    let mut phase = Phase::Cold(state);
    let mut cf_res = 0i64;
    for step in 0..3i32 {
        phase = match phase {
            Phase::Cold(mut st_inner) => {
                let v = ${emitOpBody("st_inner", `step.wrapping_add(${k2}i32)`)};
                cf_res = cf_res.wrapping_add(v);
                Phase::Hot(st_inner, v)
            }
            Phase::Hot(mut st_inner, prev) => {
                let v = mutate_b(&mut st_inner, step.wrapping_add(1));
                cf_res = cf_res.wrapping_mul(5).wrapping_add(prev).wrapping_add(v);
                Phase::Cold(st_inner)
            }
        };
    }
    state = match phase {
        Phase::Cold(st_inner) => st_inner,
        Phase::Hot(st_inner, _) => st_inner,
    };`;
    default:
      throw new Error(`unhandled cf: ${cf}`);
  }
}

const allImports = [...new Set([...st.imports, ...extraImports])].sort();
const header = [
  ...headerDirectives,
  `// Generated by scripts/fuzz/gen-standalone.mjs — seed ${seed}`,
  `// Axes: storage=${storage} op=${op} observer=${observer} cf=${cf}`,
  `#![allow(dead_code, unused_variables, unused_mut)]`,
].join("\n");

const program = `${header}

${allImports.join("\n")}

${st.defs}
${observerDefs ? `\n${observerDefs}\n` : ""}
pub fn show() {
    let mut state = init_state();
${observerInit ? `${observerInit}\n` : ""}${emitControlFlowBody()}
${observerMid ? `${observerMid}\n` : ""}    let end_val = read_state(&state);
    let obs_val = ${observerFinal};
    println!("{cf_res} {end_val} {obs_val}");
}
`;

process.stdout.write(program);
