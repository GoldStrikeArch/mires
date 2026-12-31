#!/usr/bin/env node
//
// The wasm32-LLVM-vs-JS differential fuzzer's program generator.
//
//   node scripts/fuzz/gen.mjs <seed> [--family a|b|c|d|e|f|g|h|i|j] [--include-large-enums] > prog.rs
//
// Emits one self-contained `#![no_std]` `#![no_main]` crate in the shape of an
// `examples/core-tests/` fixture: the same `extern "C"` print helpers, the same panic handler that
// prints a location and calls `js_abort`. That shape is the whole point — the SAME source has to
// compile through the ordinary LLVM backend for `wasm32-unknown-unknown` and through
// rustc_codegen_mires, so that the two runs can be compared line for line.
//
// EVERY GENERATED PROGRAM IS DEFINED BEHAVIOUR
// -------------------------------------------
// A difference between two backends only means something if the program has one meaning. So the
// generator never emits arithmetic overflow that is not `wrapping_`/`checked_`/`saturating_`/
// `overflowing_`, never shifts by an unmasked amount (`wrapping_shl`/`wrapping_shr` only), never
// indexes out of bounds, never divides by a value that could be zero outside `checked_div`, never
// reads an uninitialized or moved-from place, and never relies on unspecified NaN payload bits or
// `minNum`/`maxNum` signed-zero tie-breaking. Panics are emitted on purpose in exactly one place:
// the family `c` finale, where the program must abort on both sides after printing the same lines.
//
// THE TEN SEED FAMILIES
// ---------------------
//   a  expanded arithmetic: ALL 12 integer widths (i8..i128, u8..u128, isize, usize) + f32 & f64
//      (including -0.0, INFINITY, NEG_INFINITY, NAN, subnormals, to_bits/from_bits), wrapping /
//      checked / saturating / overflowing ops, shifts, rotates, bit ops, casts, comparisons.
//   b  aggregates & control flow: structs, nested structs, enums (3-7 variants; 10-variant enum
//      with --include-large-enums), nested Option/Result, arrays, subslices, for/while/loop with
//      break/continue and labeled loops/blocks, Fn/FnMut/FnOnce closures, and dyn Trait dispatch.
//   c  destructors & control-flow drops: Drop guards across nested scopes, loops with early
//      break/continue, match arms, mem::replace/mem::swap, moves, early returns, and a final
//      `#[track_caller]` panic the program is required to abort on.
//   d  heap & collections (`extern crate alloc`): Vec<i32>, Vec<u8>, Vec<f64>, Vec<Struct> (SoA),
//      String, Box<T>, Box<[T]>, Rc<T>, BTreeMap<i32, i32>, format!, sort_unstable, push/pop/
//      extend/retain/remove/swap_remove/chunks/windows (with `#[cfg(fuzz_wasm_alloc)]` bump
//      allocator for LLVM wasm32).
//   e  aliasing, mutable borrows, interior mutability & statics: Cell, RefCell, &mut field
//      reborrows, #[inline(never)] &mut helper mutations (abi_flat copy-back + PEA), Copy
//      mutation isolation checks, static/const tables with Option<&T> niches and NonZero,
//      core::hint::black_box barriers.
//   f  JS-engine & representation stress: structs with JS-reserved/prototype-adjacent field names
//      (constructor, toString, valueOf, hasOwnProperty, then, TAG), i64/u64 fields inside structs
//      & tight loops (i64_pair & bigint_props), multi-arm match & byte-delimiter scans
//      (switch_lut & tag_encode), and UTF-8 &str/String with ASCII + multi-byte + 4-byte astral
//      Unicode characters.
//   g  stdlib collections, slices, atomics & memory primitives (`extern crate alloc`):
//      Option::as_slice/as_mut_slice (NullNiche/SentinelNiche), array::each_ref/each_mut,
//      slice::rotate_left/rotate_right on scalars & structs, VecDeque, BinaryHeap, LinkedList,
//      String::retain on multi-byte UTF-8, AtomicBool/AtomicUsize inside structs, ManuallyDrop,
//      MaybeUninit, and core::hint::select_unpredictable with Drop counters.
//   h  trait objects, Rc<str>/Arc<str>, POD byte views, dyn upcasting & async pollers (`alloc`):
//      supertrait dyn upcasting (&dyn / Box<dyn> / Rc<dyn>), Rc<str>/Arc<str>/Rc<[u8]>/Box<str>,
//      nested zero-padding #[repr(C)] byte views via slice::from_raw_parts(_mut), Ipv6Addr,
//      NonZero<char>, u32::from_ne_bytes, manual Future polling (async blocks + combinators with
//      Waker::noop), and safe #[track_caller] forwarding chains across generics & trait methods.
//   i  Phase 5 architectural surfaces (`extern crate alloc`): bit-tagged integer <-> pointer
//      provenance (`_live_addrs` / `resolve_addr`), flat & nested POD `slice::as_chunks(_mut)`,
//      guaranteed-aligned `align_to(_mut)` & recursive POD wrappers, 1-byte `#[repr(u8)]` enum
//      byte views, selective fat-slice `&str` pointer/offset provenance (`fat_str = true`), deep
//      recursive `Box<T>` trees (depth 18..26) with `Drop` counting & `BTreeSet` set ops, and
//      uninhabited `Result<Impossible, E>` across generic boundaries.
//   j  pass-triggering optimizer stress (`extern crate alloc`): dedicated non-escaping `Vec<FlatSoa>`
//      (2..8 scalar fields) for `soa_vec`, `NullNiche`/`SentinelNiche`/`IntTag` + negative
//      `#[repr(i32)]` + in-place `Drop` enum overwrites for `enum_repr`, multi-hop `&mut` +
//      mutually recursive `$rN` spill-register calls for `abi_flat`, constant-trip unrolling /
//      hot-cold BCE / `u32_demote` / `memchr->indexOf` / `NativeVec::copyWithin` for `loop_opt`,
//      `f64` sign-bit + IEEE `min/max` + slice SROA + Copy-struct swap + dense ASCII LUT +
//      chained `==` -> switch + `i64` div/rem fusion + recursive local coalescing for `post_opt`,
//      and selective `&str` pointer/offset provenance across subslices & `BTreeMap` for `fat_str`.
//
// The family is chosen from `seed % 10` unless `--family` names one, so a run of N seeds covers all
// ten. Output is a pure function of (seed, family, flags): the same seed always produces the same
// file, which makes any reported mismatch reproducible from its seed alone.

const FAMILIES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k']
const SINGLE_TIERS = ['rcfree', 'rc_counted', 'nstr', 'soa', 'null_niche', 'cell_vec', 'btree_zst', 'union_prefix']

const argv = process.argv.slice(2)
const seed = Number(argv[0])
if (!Number.isInteger(seed) || seed < 0) {
  console.error('usage: gen.mjs <seed> [--family a|b|c|d|e|f|g|h|i|j|k] [--include-large-enums] [--single-tier] [--tier <name>]')
  process.exit(2)
}

let familyFlag = null
let includeLargeEnums = false
let singleTier = false
let tierOpt = null
for (let i = 1; i < argv.length; i += 1) {
  if (argv[i] === '--family') {
    familyFlag = argv[i + 1] ?? ''
    i += 1
  } else if (argv[i] === '--include-large-enums') {
    includeLargeEnums = true
  } else if (argv[i] === '--single-tier') {
    singleTier = true
  } else if (argv[i] === '--tier') {
    tierOpt = argv[i + 1] ?? ''
    singleTier = true
    i += 1
  } else {
    console.error(`gen.mjs: unknown option: ${argv[i]}`)
    process.exit(2)
  }
}

if (familyFlag !== null && !FAMILIES.includes(familyFlag)) {
  console.error(`gen.mjs: --family must be one of ${FAMILIES.join(', ')} (got ${familyFlag})`)
  process.exit(2)
}
if (tierOpt !== null && !SINGLE_TIERS.includes(tierOpt)) {
  console.error(`gen.mjs: --tier must be one of ${SINGLE_TIERS.join(', ')} (got ${tierOpt})`)
  process.exit(2)
}
const family = familyFlag ?? FAMILIES[seed % FAMILIES.length]

// mulberry32: 32 bits of state, no dependencies, identical everywhere.
function mulberry32(state) {
  let a = (state + 0x6d2b79f5) >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const random = mulberry32(seed * 2654435761 + 12345)
const int = (min, max) => min + Math.floor(random() * (max - min + 1))
const pick = (values) => values[int(0, values.length - 1)]
const chance = (probability) => random() < probability

// ---------------------------------------------------------------------------- integer & float tables

const CONSTANTS = {
  i8: () => pick(['0', '1', '-1', '2', '-7', '63', '127', '-128', 'i8::MIN', 'i8::MAX', String(int(-120, 120))]),
  u8: () => pick(['0', '1', '2', '7', '127', '128', '255', 'u8::MAX', String(int(0, 255))]),
  i16: () => pick(['0', '1', '-1', '2', '-13', '255', '-256', '32767', '-32768', 'i16::MIN', 'i16::MAX', String(int(-30000, 30000))]),
  u16: () => pick(['0', '1', '2', '255', '256', '32767', '65535', 'u16::MAX', String(int(0, 65535))]),
  i32: () => pick(['0', '1', '-1', '2', '-7', '31', '255', '65535', '1073741823', 'i32::MIN', 'i32::MAX', String(int(-10000, 10000))]),
  u32: () => pick(['0', '1', '2', '255', '65535', '4294967295', 'u32::MAX', String(int(0, 100000))]),
  i64: () => pick(['0', '1', '-1', '9007199254740993', '-9007199254740993', 'i64::MIN', 'i64::MAX', String(int(-1000000, 1000000))]),
  u64: () => pick(['0', '1', '18446744073709551615', 'u64::MAX', '9007199254740993', String(int(0, 1000000))]),
  i128: () => pick(['0', '1', '-1', '18446744073709551617', '-18446744073709551617', 'i128::MIN', 'i128::MAX', String(int(-1000000, 1000000))]),
  u128: () => pick(['0', '1', '340282366920938463463374607431768211455', 'u128::MAX', '18446744073709551617', String(int(0, 1000000))]),
  isize: () => pick(['0', '1', '-1', '2', '-17', '255', '65535', 'isize::MIN', 'isize::MAX', String(int(-5000, 5000))]),
  usize: () => pick(['0', '1', '2', '255', '65535', 'usize::MAX', String(int(0, 50000))]),
}

const BITS = {
  i8: 8,
  u8: 8,
  i16: 16,
  u16: 16,
  i32: 32,
  u32: 32,
  i64: 64,
  u64: 64,
  i128: 128,
  u128: 128,
  isize: 32,
  usize: 32,
}
const INT_TYPES = Object.keys(CONSTANTS)

// A negative literal is parenthesized: `-1i64.count_ones()` parses as `-(1i64.count_ones())`.
const literal = (type) => {
  const value = CONSTANTS[type]()
  const spelled = /^[a-z]/.test(value) ? value : `${value}${type}`
  return spelled.startsWith('-') ? `(${spelled})` : spelled
}

const PRINTERS = {
  i8: (e) => `print_i32((${e}) as i32);`,
  u8: (e) => `print_u32((${e}) as u32);`,
  i16: (e) => `print_i32((${e}) as i32);`,
  u16: (e) => `print_u32((${e}) as u32);`,
  i32: (e) => `print_i32(${e});`,
  u32: (e) => `print_u32(${e});`,
  i64: (e) => `print_i64(${e});`,
  u64: (e) => `print_u64(${e});`,
  i128: (e) => `print_i128(${e});`,
  u128: (e) => `print_u128(${e});`,
  isize: (e) => `print_i32((${e}) as i32);`,
  usize: (e) => `print_usize(${e});`,
}

const F32_CONSTANTS = () =>
  pick([
    '0.0f32',
    '(-0.0f32)',
    '1.0f32',
    '(-1.0f32)',
    '0.5f32',
    '(-3.25f32)',
    '16777217.0f32',
    'f32::INFINITY',
    'f32::NEG_INFINITY',
    'f32::NAN',
    'f32::MIN_POSITIVE',
    'f32::from_bits(1u32)',
    `(${int(-500, 500)} as f32 * 0.25f32)`,
  ])

const F64_CONSTANTS = () =>
  pick([
    '0.0f64',
    '(-0.0f64)',
    '1.0f64',
    '(-1.0f64)',
    '0.5f64',
    '(-3.25f64)',
    '1e18f64',
    '(-1e18f64)',
    'f64::INFINITY',
    'f64::NEG_INFINITY',
    'f64::NAN',
    'f64::MIN_POSITIVE',
    'f64::from_bits(1u64)',
    `(${int(-5000, 5000)} as f64 * 0.125f64)`,
  ])

// ---------------------------------------------------------------------------- family a

function familyA() {
  const items = `
fn log_f32_safe(x: f32) {
    print_bool(x.is_nan());
    print_bool(x.is_infinite());
    print_bool(x.is_finite());
    if x.is_nan() {
        print_str("f32:nan");
    } else {
        print_f64(x as f64);
        let bits = x.to_bits();
        print_u32(bits);
        let round = f32::from_bits(bits);
        print_u32(round.to_bits());
        print_bool(round.is_sign_negative());
    }
}

fn log_f64_safe(x: f64) {
    print_bool(x.is_nan());
    print_bool(x.is_infinite());
    print_bool(x.is_finite());
    if x.is_nan() {
        print_str("f64:nan");
    } else {
        print_f64(x);
        let bits = x.to_bits();
        print_u64(bits);
        let round = f64::from_bits(bits);
        print_u64(round.to_bits());
        print_bool(round.is_sign_negative());
    }
}
`
  const lines = []
  const live = Object.fromEntries(INT_TYPES.map((type) => [type, []]))
  let next = 0
  const name = () => `v${next++}`

  const operand = (type) => {
    const pool = live[type]
    return pool.length > 0 && chance(0.6) ? pick(pool) : literal(type)
  }

  const bind = (type, expression) => {
    const binding = name()
    lines.push(`    let ${binding}: ${type} = ${expression};`)
    live[type].push(binding)
    if (chance(0.75)) lines.push(`    ${PRINTERS[type](binding)}`)
    return binding
  }

  const arithmetic = (type) => {
    const a = operand(type)
    const b = operand(type)
    const shift = `${int(0, BITS[type] + 8)}u32`
    return pick([
      `${a}.wrapping_add(${b})`,
      `${a}.wrapping_sub(${b})`,
      `${a}.wrapping_mul(${b})`,
      `${a}.wrapping_neg()`,
      `${a}.checked_add(${b}).unwrap_or(${literal(type)})`,
      `${a}.checked_sub(${b}).unwrap_or(${literal(type)})`,
      `${a}.checked_mul(${b}).unwrap_or(${literal(type)})`,
      `${a}.checked_div(${b}).unwrap_or(${literal(type)})`,
      `${a}.checked_rem(${b}).unwrap_or(${literal(type)})`,
      `${a}.saturating_add(${b})`,
      `${a}.saturating_sub(${b})`,
      `${a}.saturating_mul(${b})`,
      `${a}.wrapping_shl(${shift})`,
      `${a}.wrapping_shr(${shift})`,
      `${a}.rotate_left(${shift})`,
      `${a}.rotate_right(${shift})`,
      `${a} & ${b}`,
      `${a} | ${b}`,
      `${a} ^ ${b}`,
      `!${a}`,
      `${a}.count_ones() as ${type}`,
      `${a}.leading_zeros() as ${type}`,
      `${a}.trailing_zeros() as ${type}`,
      `${a}.swap_bytes()`,
      `${a}.reverse_bits()`,
      `if ${a} > ${b} { ${a} } else { ${b} }`,
      `${a}.min(${b})`,
      `${a}.max(${b})`,
    ])
  }

  // Hit every single one of the 12 integer widths at least once, plus extra random ops.
  for (let index = 0; index < INT_TYPES.length + int(4, 8); index += 1) {
    const type = index < INT_TYPES.length ? INT_TYPES[index] : pick(INT_TYPES)
    bind(type, arithmetic(type))
  }

  // Overflowing ops (checking both wrapped value and overflow boolean flag).
  for (let index = 0; index < int(4, 6); index += 1) {
    const type = pick(INT_TYPES)
    const a = operand(type)
    const b = operand(type)
    const op = pick(['overflowing_add', 'overflowing_sub', 'overflowing_mul'])
    const r = name()
    lines.push(`    let (${r}_val, ${r}_ov) = ${a}.${op}(${b});`)
    lines.push(`    ${PRINTERS[type](`${r}_val`)}`)
    lines.push(`    print_bool(${r}_ov);`)
    live[type].push(`${r}_val`)
  }

  // Integer-to-integer casts across all widths.
  for (let index = 0; index < int(5, 8); index += 1) {
    const from = pick(INT_TYPES)
    const to = pick(INT_TYPES)
    bind(to, `${operand(from)} as ${to}`)
  }

  // f32 and f64 arithmetic, special values (-0.0, INF, -INF, NAN, subnormals), to_bits/from_bits.
  const liveF32 = []
  const liveF64 = []
  const opF32 = () => (liveF32.length > 0 && chance(0.55) ? pick(liveF32) : F32_CONSTANTS())
  const opF64 = () => (liveF64.length > 0 && chance(0.55) ? pick(liveF64) : F64_CONSTANTS())

  // Always explicitly exercise -0.0, INFINITY, NEG_INFINITY, NAN in both f32 and f64.
  lines.push(`    log_f32_safe(-0.0f32);`)
  lines.push(`    log_f32_safe(f32::INFINITY);`)
  lines.push(`    log_f32_safe(f32::NEG_INFINITY);`)
  lines.push(`    log_f32_safe(f32::NAN);`)
  lines.push(`    log_f64_safe(-0.0f64);`)
  lines.push(`    log_f64_safe(f64::INFINITY);`)
  lines.push(`    log_f64_safe(f64::NEG_INFINITY);`)
  lines.push(`    log_f64_safe(f64::NAN);`)

  for (let index = 0; index < int(3, 5); index += 1) {
    const fa = opF32()
    const fb = opF32()
    const binding = name()
    const expr = pick([
      `${fa} + ${fb}`,
      `${fa} - ${fb}`,
      `${fa} * ${fb}`,
      `${fa} / ${fb}`,
      `${fa} % ${fb}`,
      `-${fa}`,
      `${fa}.recip()`,
      `${operand(pick(INT_TYPES))} as f32`,
      `(${opF64()}) as f32`,
    ])
    lines.push(`    let ${binding}: f32 = ${expr};`)
    lines.push(`    log_f32_safe(${binding});`)
    liveF32.push(binding)
  }

  for (let index = 0; index < int(3, 5); index += 1) {
    const fa = opF64()
    const fb = opF64()
    const binding = name()
    const expr = pick([
      `${fa} + ${fb}`,
      `${fa} - ${fb}`,
      `${fa} * ${fb}`,
      `${fa} / ${fb}`,
      `${fa} % ${fb}`,
      `-${fa}`,
      `${fa}.recip()`,
      `${operand(pick(INT_TYPES))} as f64`,
      `(${opF32()}) as f64`,
    ])
    lines.push(`    let ${binding}: f64 = ${expr};`)
    lines.push(`    log_f64_safe(${binding});`)
    liveF64.push(binding)
  }

  // Float-to-integer saturating casts across widths (including NaN and infinities).
  for (let index = 0; index < int(4, 6); index += 1) {
    const to = pick(INT_TYPES)
    if (chance(0.5)) {
      const f = opF32()
      lines.push(`    ${PRINTERS[to](`(${f}) as ${to}`)}`)
    } else {
      const f = opF64()
      lines.push(`    ${PRINTERS[to](`(${f}) as ${to}`)}`)
    }
  }

  // Comparisons across integers and floats (plus total_cmp on non-NaN pairs).
  for (let index = 0; index < int(4, 6); index += 1) {
    const type = pick(INT_TYPES)
    const a = operand(type)
    const b = operand(type)
    lines.push(`    print_bool(${a} ${pick(['<', '<=', '>', '>=', '==', '!='])} ${b});`)
  }
  for (let index = 0; index < 2; index += 1) {
    const fa = opF64()
    const fb = opF64()
    lines.push(`    print_bool((${fa}) ${pick(['<', '<=', '>', '>=', '==', '!='])} (${fb}));`)
    lines.push(`    if !(${fa}).is_nan() && !(${fb}).is_nan() {`)
    lines.push(`        print_i32((${fa}).total_cmp(&(${fb})) as i32);`)
    lines.push(`    }`)
  }

  return { body: lines.join('\n'), items, abort: false, usesAlloc: false }
}

// ---------------------------------------------------------------------------- family b

function familyB() {
  const largeEnumItems = includeLargeEnums
    ? `
#[derive(Clone, Copy)]
enum LargeOp {
    V0,
    V1(i32),
    V2(i32, i32),
    V3 { a: u16, b: i16 },
    V4(u32),
    V5(bool, i32),
    V6(i32, u8),
    V7,
    V8(i64),
    V9(i32, i32, i32),
}

fn eval_large_op(op: LargeOp) -> i32 {
    match op {
        LargeOp::V0 => 11,
        LargeOp::V1(x) => x.wrapping_mul(3),
        LargeOp::V2(a, b) => a.wrapping_sub(b),
        LargeOp::V3 { a, b } => (a as i32).wrapping_add(b as i32),
        LargeOp::V4(u) => (u as i32).wrapping_add(7),
        LargeOp::V5(flag, x) => if flag { x } else { x.wrapping_neg() },
        LargeOp::V6(x, s) => x.wrapping_shl((s & 7) as u32),
        LargeOp::V7 => -19,
        LargeOp::V8(w) => (w as i32) ^ ((w >> 32) as i32),
        LargeOp::V9(a, b, c) => a.wrapping_add(b).wrapping_add(c),
    }
}
`
    : ''

  const items = `
#[derive(Clone, Copy, PartialEq)]
struct Point {
    x: i32,
    y: i32,
}

#[derive(Clone, Copy, PartialEq)]
struct Nested {
    origin: Point,
    scale: u16,
    active: bool,
}

struct Wrapper(i32, u32);

struct Consumed {
    seed: i32,
}

#[derive(Clone, Copy)]
enum Shape {
    Empty,
    Single(i32),
    Pair(i32, i32),
    Rect { w: u16, h: u16 },
    Scaled(Point, i32),
    Flagged(bool, i32),
}

trait Describe {
    fn value(&self) -> i32;
}

impl Describe for Point {
    fn value(&self) -> i32 {
        self.x.wrapping_mul(${int(2, 9)}).wrapping_add(self.y)
    }
}

impl Describe for Nested {
    fn value(&self) -> i32 {
        let base = self.origin.value().wrapping_add(self.scale as i32);
        if self.active { base } else { base.wrapping_neg() }
    }
}

impl Describe for Wrapper {
    fn value(&self) -> i32 {
        self.0.wrapping_sub(self.1 as i32)
    }
}

fn area(shape: Shape) -> i32 {
    match shape {
        Shape::Empty => ${int(-50, 50)},
        Shape::Single(value) => value.wrapping_mul(value),
        Shape::Pair(a, b) => a.wrapping_mul(b),
        Shape::Rect { w, h } => (w as i32).wrapping_mul(h as i32),
        Shape::Scaled(p, k) => p.x.wrapping_add(p.y).wrapping_mul(k),
        Shape::Flagged(f, v) => if f { v.wrapping_add(5) } else { v.wrapping_sub(5) },
    }
}

fn halve(value: i32) -> Option<i32> {
    if value % 2 == 0 { Some(value / 2) } else { None }
}

fn chain(value: i32) -> Option<i32> {
    let first = halve(value)?;
    let second = halve(first)?;
    Some(second.wrapping_add(${int(1, 20)}))
}

fn call_fn<F: Fn(i32) -> i32>(f: &F, x: i32) -> i32 {
    f(x).wrapping_add(f(x.wrapping_add(1)))
}

fn call_fn_once<F: FnOnce(i32) -> i32>(f: F, x: i32) -> i32 {
    f(x)
}
${largeEnumItems}`

  const lines = []
  let next = 0
  const name = () => `b${next++}`

  const recipes = [
    // 0: structs, nested structs, and dyn Trait slice dispatch
    () => {
      const p = name()
      lines.push(`    let ${p} = Point { x: ${int(-100, 100)}, y: ${int(-100, 100)} };`)
      lines.push(`    let ${p}_n = Nested { origin: ${p}, scale: ${int(1, 40)}u16, active: ${chance(0.5)} };`)
      lines.push(`    let ${p}_w = Wrapper(${int(-200, 200)}, ${int(0, 200)}u32);`)
      lines.push(`    print_bool(${p} == Point { x: ${int(-3, 3)}, y: ${int(-3, 3)} });`)
      lines.push(`    let ${p}_objs: [&dyn Describe; 3] = [&${p}, &${p}_n, &${p}_w];`)
      lines.push(`    for obj in ${p}_objs {`)
      lines.push(`        print_i32(obj.value());`)
      lines.push(`    }`)
    },
    // 1: 6-variant enum matching
    () => {
      const s = name()
      const variant = pick([
        'Shape::Empty',
        `Shape::Single(${int(-40, 40)})`,
        `Shape::Pair(${int(-40, 40)}, ${int(-40, 40)})`,
        `Shape::Rect { w: ${int(1, 30)}u16, h: ${int(1, 30)}u16 }`,
        `Shape::Scaled(Point { x: ${int(-20, 20)}, y: ${int(-20, 20)} }, ${int(-5, 5)})`,
        `Shape::Flagged(${chance(0.5)}, ${int(-50, 50)})`,
      ])
      lines.push(`    let ${s} = ${variant};`)
      lines.push(`    print_i32(area(${s}));`)
      lines.push(`    print_i32(match ${s} {`)
      lines.push(`        Shape::Empty => ${int(-9, 9)},`)
      lines.push(`        Shape::Single(v) => v,`)
      lines.push(`        Shape::Pair(a, b) => a.wrapping_add(b),`)
      lines.push(`        Shape::Rect { w, h } => (w as i32) - (h as i32),`)
      lines.push(`        Shape::Scaled(p, k) => p.x.wrapping_mul(k),`)
      lines.push(`        Shape::Flagged(f, v) => if f { v } else { -v },`)
      lines.push(`    });`)
    },
    // 2: nested Option/Result combinators + ?
    () => {
      const o = name()
      const nestedOpt = pick([
        'None',
        'Some(None)',
        `Some(Some(${int(-60, 60)}))`,
      ])
      const nestedRes = pick([
        `Ok(Some(${int(-50, 50)}))`,
        'Ok(None)',
        `Err(${int(-50, 50)})`,
      ])
      lines.push(`    let ${o}: Option<Option<i32>> = ${nestedOpt};`)
      lines.push(`    print_i32(${o}.flatten().and_then(halve).unwrap_or(${int(-9, 9)}));`)
      lines.push(`    let ${o}_r: Result<Option<i32>, i32> = ${nestedRes};`)
      lines.push(`    print_bool(${o}_r.is_ok());`)
      lines.push(`    print_i32(${o}_r.map(|inner| inner.unwrap_or(${int(-5, 5)})).unwrap_or_else(|e| e.wrapping_sub(3)));`)
      lines.push(`    print_i32(chain(${int(-32, 32)}).unwrap_or(${int(-9, 9)}));`)
    },
    // 3: real control flow (for/while/labeled loop/labeled block + range BCE)
    () => {
      const cf = name()
      const values = Array.from({ length: int(6, 10) }, () => int(-25, 25))
      const stop = int(10, 40)
      lines.push(`    let ${cf}_arr = [${values.map((v) => `${v}i32`).join(', ')}];`)
      lines.push(`    let mut ${cf}_sum = 0i32;`)
      lines.push(`    for i in 0..${cf}_arr.len() {`)
      lines.push(`        let v = ${cf}_arr[i];`)
      lines.push(`        if v == 0 { continue; }`)
      lines.push(`        ${cf}_sum = ${cf}_sum.wrapping_add(v.wrapping_mul((i as i32) + 1));`)
      lines.push(`        if ${cf}_sum > ${stop} { break; }`)
      lines.push(`    }`)
      lines.push(`    print_i32(${cf}_sum);`)
      lines.push(`    let mut ${cf}_w = 0usize;`)
      lines.push(`    let mut ${cf}_wacc = 1i32;`)
      lines.push(`    while ${cf}_w < ${cf}_arr.len() && ${cf}_wacc < 500 {`)
      lines.push(`        let x = ${cf}_arr[${cf}_w];`)
      lines.push(`        ${cf}_w += 1;`)
      lines.push(`        if x < -15 { continue; }`)
      lines.push(`        ${cf}_wacc = ${cf}_wacc.wrapping_add(x.wrapping_abs());`)
      lines.push(`    }`)
      lines.push(`    print_i32(${cf}_wacc);`)
      lines.push(`    let ${cf}_outer = 'outer: loop {`)
      lines.push(`        let mut acc = ${int(1, 9)}i32;`)
      lines.push(`        for i in 0..${cf}_arr.len() {`)
      lines.push(`            for j in 0..3usize {`)
      lines.push(`                acc = acc.wrapping_add(${cf}_arr[i]).wrapping_add(j as i32);`)
      lines.push(`                if acc % 7 == 0 { break 'outer acc; }`)
      lines.push(`            }`)
      lines.push(`        }`)
      lines.push(`        break 'outer acc.wrapping_add(13);`)
      lines.push(`    };`)
      lines.push(`    print_i32(${cf}_outer);`)
      lines.push(`    let ${cf}_blk: i32 = 'blk: {`)
      lines.push(`        if ${cf}_outer % 2 == 0 { break 'blk ${cf}_outer.wrapping_mul(3); }`)
      lines.push(`        ${cf}_outer.wrapping_sub(5)`)
      lines.push(`    };`)
      lines.push(`    print_i32(${cf}_blk);`)
    },
    // 4: arrays, subslices, iterators & windows
    () => {
      const a = name()
      const values = Array.from({ length: int(5, 8) }, () => int(-30, 30))
      lines.push(`    let ${a} = [${values.map((v) => `${v}i32`).join(', ')}];`)
      const start = int(0, values.length - 3)
      const end = int(start + 2, values.length)
      lines.push(`    let ${a}_slice = &${a}[${start}..${end}];`)
      lines.push(`    print_usize(${a}_slice.len());`)
      lines.push(`    print_i32(${a}_slice.iter().copied().fold(0i32, |x, y| x.wrapping_add(y)));`)
      lines.push(`    for win in ${a}_slice.windows(2) {`)
      lines.push(`        print_i32(win[0].wrapping_sub(win[1]));`)
      lines.push(`    }`)
      lines.push(`    print_i32((0..${int(3, 9)}i32).rev().take(${int(1, 4)}).sum::<i32>());`)
      lines.push(`    print_i32((0..${int(2, 6)}i32).zip(${int(5, 9)}..${int(10, 14)}i32).map(|(x, y)| x.wrapping_mul(y)).sum::<i32>());`)
    },
    // 5: Fn, FnMut, and FnOnce closures
    () => {
      const c = name()
      const factor = int(2, 7)
      lines.push(`    let ${c}_k = ${int(-20, 20)}i32;`)
      lines.push(`    let ${c}_fn = |x: i32| x.wrapping_mul(${factor}).wrapping_add(${c}_k);`)
      lines.push(`    print_i32(call_fn(&${c}_fn, ${int(-10, 10)}));`)
      lines.push(`    let mut ${c}_acc = ${int(-10, 10)}i32;`)
      lines.push(`    let mut ${c}_mut = |delta: i32| { ${c}_acc = ${c}_acc.wrapping_add(delta); ${c}_acc };`)
      lines.push(`    print_i32(${c}_mut(${int(-15, 15)}));`)
      lines.push(`    print_i32(${c}_mut(${int(-15, 15)}));`)
      lines.push(`    let ${c}_owned = Consumed { seed: ${int(-30, 30)} };`)
      lines.push(`    let ${c}_once = move |x: i32| { let moved = ${c}_owned; moved.seed.wrapping_mul(x) };`)
      lines.push(`    print_i32(call_fn_once(${c}_once, ${int(-8, 8)}));`)
    },
  ]

  // Always include dyn Trait, control flow, and closures; add random extra recipes.
  recipes[0]()
  recipes[3]()
  recipes[5]()
  for (let index = 0; index < int(2, 4); index += 1) pick(recipes)()

  if (includeLargeEnums) {
    const lg = name()
    lines.push(`    let ${lg}_ops = [`)
    lines.push(`        LargeOp::V0, LargeOp::V1(${int(-20, 20)}), LargeOp::V2(${int(-20, 20)}, ${int(-20, 20)}),`)
    lines.push(`        LargeOp::V3 { a: ${int(0, 50)}u16, b: ${int(-50, 50)}i16 }, LargeOp::V4(${int(0, 99)}u32),`)
    lines.push(`        LargeOp::V5(${chance(0.5)}, ${int(-30, 30)}), LargeOp::V6(${int(-20, 20)}, ${int(0, 7)}u8),`)
    lines.push(`        LargeOp::V7, LargeOp::V8(${int(-500, 500)}i64), LargeOp::V9(1, 2, ${int(-9, 9)}),`)
    lines.push(`    ];`)
    lines.push(`    for op in ${lg}_ops { print_i32(eval_large_op(op)); }`)
  }

  return { body: lines.join('\n'), items, abort: false, usesAlloc: false }
}

// ---------------------------------------------------------------------------- family c

function familyC() {
  const items = `
struct Guard(i32);

impl Drop for Guard {
    fn drop(&mut self) {
        print_i32(self.0);
    }
}

struct Pair {
    first: Guard,
    second: Guard,
}

enum Held {
    Empty,
    One(Guard),
    Two(Guard, Guard),
}

fn consume(guard: Guard) -> i32 {
    let value = guard.0;
    print_str("consume");
    value.wrapping_mul(${int(2, 5)})
}

fn early(value: i32) -> i32 {
    let _guard = Guard(${int(100, 199)});
    if value > ${int(-10, 10)} {
        print_str("early");
        return value.wrapping_add(${int(1, 9)});
    }
    let _later = Guard(${int(200, 299)});
    print_str("late");
    value.wrapping_sub(${int(1, 9)})
}

#[track_caller]
fn demand(value: Option<i32>) -> i32 {
    value.unwrap()
}
`
  const lines = []
  let next = 0
  const name = () => `g${next++}`

  const recipes = [
    // Nested scopes
    () => {
      const g = name()
      lines.push(`    {`)
      lines.push(`        let _${g}_a = Guard(${int(1, 40)});`)
      lines.push(`        {`)
      lines.push(`            let _${g}_b = Guard(${int(41, 80)});`)
      lines.push(`            print_str("inner-scope");`)
      lines.push(`        }`)
      lines.push(`        print_str("outer-scope");`)
      lines.push(`    }`)
    },
    // Struct pair + explicit drop
    () => {
      const p = name()
      lines.push(`    let ${p} = Pair { first: Guard(${int(1, 40)}), second: Guard(${int(41, 80)}) };`)
      lines.push(`    print_i32(${p}.first.0.wrapping_add(${p}.second.0));`)
      lines.push(`    drop(${p});`)
    },
    // Loop with live Guard + continue & break
    () => {
      const lp = name()
      const base = int(300, 390)
      lines.push(`    'lp_${lp}: for i in 0..5i32 {`)
      lines.push(`        let _${lp}_iter = Guard(${base} + i);`)
      lines.push(`        if i == 1 {`)
      lines.push(`            let _${lp}_cont = Guard(${base + 10} + i);`)
      lines.push(`            print_str("loop-continue");`)
      lines.push(`            continue 'lp_${lp};`)
      lines.push(`        }`)
      lines.push(`        if i == 3 {`)
      lines.push(`            let _${lp}_brk = Guard(${base + 20} + i);`)
      lines.push(`            print_str("loop-break");`)
      lines.push(`            break 'lp_${lp};`)
      lines.push(`        }`)
      lines.push(`        print_i32(i);`)
      lines.push(`    }`)
    },
    // Match arm moving vs dropping enum payload guards
    () => {
      const m = name()
      const init = pick([
        `Held::One(Guard(${int(400, 440)}))`,
        `Held::Two(Guard(${int(441, 470)}), Guard(${int(471, 499)}))`,
        'Held::Empty',
      ])
      lines.push(`    let ${m} = ${init};`)
      lines.push(`    match ${m} {`)
      lines.push(`        Held::Empty => print_str("held-empty"),`)
      lines.push(`        Held::One(g) => { print_i32(consume(g)); }`)
      lines.push(`        Held::Two(a, b) => { print_i32(a.0.wrapping_add(b.0)); }`)
      lines.push(`    }`)
    },
    // mem::replace and mem::swap
    () => {
      const s = name()
      lines.push(`    let mut ${s}_a = Guard(${int(500, 530)});`)
      lines.push(`    let mut ${s}_b = Guard(${int(531, 560)});`)
      lines.push(`    let ${s}_old = core::mem::replace(&mut ${s}_a, Guard(${int(561, 590)}));`)
      lines.push(`    print_i32(${s}_old.0);`)
      lines.push(`    drop(${s}_old);`)
      lines.push(`    core::mem::swap(&mut ${s}_a, &mut ${s}_b);`)
      lines.push(`    print_i32(${s}_a.0);`)
      lines.push(`    print_i32(${s}_b.0);`)
    },
    // Early return + move
    () => {
      lines.push(`    print_i32(early(${int(-20, 20)}));`)
      lines.push(`    print_i32(consume(Guard(${int(600, 690)})));`)
    },
  ]

  // Guarantee loop drops, match drops, and mem::replace/swap are exercised every run.
  recipes[2]()
  recipes[3]()
  recipes[4]()
  for (let index = 0; index < int(2, 4); index += 1) pick(recipes)()

  // The finale: a `#[track_caller]` panic. Both backends must print the exact location and abort.
  lines.push(`    print_str("about to panic");`)
  lines.push(`    let missing: Option<i32> = None;`)
  lines.push(`    print_i32(demand(missing));`)
  lines.push(`    print_str("unreachable");`)

  return { body: lines.join('\n'), items, abort: true, usesAlloc: false }
}

// ---------------------------------------------------------------------------- family d

function familyD() {
  const items = `
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy, PartialEq)]
struct Item {
    id: i32,
    weight: u32,
    score: f64,
}

/// Non-escaping flat scalar record kept strictly inside \`Vec<SoaRecord>\` and slices
/// (never boxed, \`Rc\`'d, or coerced to \`dyn\`) so \`soa_vec\` selects it.
#[derive(Clone, Copy)]
struct SoaRecord {
    id: i32,
    weight: u32,
    score: f64,
    active: bool,
}

#[inline(never)]
fn soa_record_update_and_sum(recs: &mut [SoaRecord], bias: i32) -> (i32, u32, f64) {
    let mut id_acc = 0i32;
    let mut w_acc = 0u32;
    let mut s_acc = 0.0f64;
    let mut i = 0usize;
    while i < recs.len() {
        let rec = &mut recs[i];
        if rec.active {
            rec.id = rec.id.wrapping_add(bias);
            rec.weight = rec.weight.wrapping_add(3);
            rec.score += 0.5f64;
        } else {
            rec.id = rec.id.wrapping_sub(1);
        }
        rec.active = !rec.active;
        id_acc = id_acc.wrapping_add(rec.id);
        w_acc = w_acc.wrapping_add(rec.weight);
        s_acc += rec.score;
        i += 1;
    }
    (id_acc, w_acc, s_acc)
}

#[inline(never)]
fn soa_record_slice_read(recs: &[SoaRecord]) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < recs.len() {
        let step = if recs[i].active { recs[i].id } else { recs[i].weight as i32 };
        acc = acc.wrapping_mul(7).wrapping_add(step);
        i += 1;
    }
    acc
}

trait Eval {
    fn eval(&self) -> i32;
}

impl Eval for Item {
    fn eval(&self) -> i32 {
        self.id.wrapping_mul(3).wrapping_add(self.weight as i32)
    }
}
`
  const lines = []
  let next = 0
  const name = () => `d${next++}`

  const recipes = [
    // 0: Vec<i32> & Vec<u8> full operation suite
    () => {
      const v = name()
      const init = Array.from({ length: int(5, 9) }, () => int(-40, 40))
      lines.push(`    let mut ${v}: Vec<i32> = vec![${init.map((x) => `${x}i32`).join(', ')}];`)
      lines.push(`    ${v}.push(${int(-50, 50)});`)
      lines.push(`    ${v}.extend([${int(-20, 20)}, ${int(-20, 20)}, ${int(-20, 20)}]);`)
      lines.push(`    print_i32(${v}.pop().unwrap_or(0));`)
      lines.push(`    if ${v}.len() > 3 { print_i32(${v}.remove(1)); }`)
      lines.push(`    if ${v}.len() > 2 { print_i32(${v}.swap_remove(0)); }`)
      lines.push(`    ${v}.retain(|&x| x != ${int(-5, 5)});`)
      lines.push(`    ${v}.sort_unstable();`)
      lines.push(`    print_usize(${v}.len());`)
      lines.push(`    for ch in ${v}.chunks(3) {`)
      lines.push(`        print_i32(ch.iter().copied().fold(0i32, |a, b| a.wrapping_add(b)));`)
      lines.push(`    }`)
      lines.push(`    for win in ${v}.windows(2) {`)
      lines.push(`        print_i32(win[1].wrapping_sub(win[0]));`)
      lines.push(`    }`)
      const bytes = Array.from({ length: int(5, 8) }, () => int(65, 90))
      lines.push(`    let mut ${v}_b: Vec<u8> = vec![${bytes.join(', ')}];`)
      lines.push(`    ${v}_b.push(${int(65, 90)}u8);`)
      lines.push(`    ${v}_b.sort_unstable();`)
      lines.push(`    ${v}_b.dedup();`)
      lines.push(`    print_u32(${v}_b.iter().map(|&b| b as u32).sum::<u32>());`)
    },
    // 1: Vec<f64> & Vec<SoaRecord> (stresses typed arrays and non-escaping SoA product lanes)
    () => {
      const s = name()
      lines.push(`    let mut ${s}_f: Vec<f64> = Vec::with_capacity(8);`)
      for (let i = 0; i < int(4, 7); i += 1) {
        lines.push(`    ${s}_f.push(${int(-50, 50)} as f64 * 0.25f64);`)
      }
      lines.push(`    let mut ${s}_fsum = 0.0f64;`)
      lines.push(`    for &x in &${s}_f { ${s}_fsum += x; }`)
      lines.push(`    print_f64(${s}_fsum);`)
      lines.push(`    let mut ${s}_recs: Vec<SoaRecord> = Vec::with_capacity(8);`)
      const nRecs = int(6, 10)
      for (let i = 0; i < nRecs; i += 1) {
        lines.push(`    ${s}_recs.push(SoaRecord { id: ${int(-30, 30)}, weight: ${int(1, 50)}u32, score: ${int(-20, 20)} as f64 * 0.5f64, active: ${chance(0.5) ? 'true' : 'false'} });`)
      }
      lines.push(`    let (${s}_id_acc, ${s}_w_acc, ${s}_s_acc) = soa_record_update_and_sum(&mut ${s}_recs, ${int(-11, 11)}i32);`)
      lines.push(`    print_i32(${s}_id_acc);`)
      lines.push(`    print_u32(${s}_w_acc);`)
      lines.push(`    print_f64(${s}_s_acc);`)
      lines.push(`    print_i32(soa_record_slice_read(&${s}_recs[1..]));`)
      lines.push(`    if let Some(last) = ${s}_recs.pop() {`)
      lines.push(`        print_i32(last.id);`)
      lines.push(`        print_u32(last.weight);`)
      lines.push(`        print_f64(last.score);`)
      lines.push(`        print_bool(last.active);`)
      lines.push(`    }`)
      lines.push(`    let mut ${s}_ro_acc = 0i32;`)
      lines.push(`    let mut ${s}_idx = 0usize;`)
      lines.push(`    while ${s}_idx < ${s}_recs.len() {`)
      lines.push(`        ${s}_ro_acc = ${s}_ro_acc.wrapping_add(${s}_recs[${s}_idx].id).wrapping_add(${s}_recs[${s}_idx].weight as i32);`)
      lines.push(`        ${s}_idx += 1;`)
      lines.push(`    }`)
      lines.push(`    print_i32(${s}_ro_acc);`)
    },
    // 2: String + format!
    () => {
      const st = name()
      const a = int(-200, 200)
      const b = int(0, 65535)
      lines.push(`    let mut ${st} = String::from("k=");`)
      lines.push(`    ${st}.push_str(&format!("{}:{:04x}:{:>5}", ${a}i32, ${b}u32, "hi"));`)
      lines.push(`    ${st}.push('!');`)
      lines.push(`    print_str(&${st});`)
      lines.push(`    print_usize(${st}.len());`)
      lines.push(`    if let Some(ch) = ${st}.pop() { print_u32(ch as u32); }`)
      lines.push(`    let ${st}_rep = ${st}.replace(":", "|");`)
      lines.push(`    print_str(&${st}_rep);`)
    },
    // 3: Box<T>, Box<[T]>, Box<dyn Eval>, Rc<T>
    () => {
      const bx = name()
      lines.push(`    let ${bx}_item = Box::new(Item { id: ${int(-50, 50)}, weight: ${int(1, 99)}u32, score: 1.5f64 });`)
      lines.push(`    print_i32(${bx}_item.eval());`)
      lines.push(`    let ${bx}_dyn: Box<dyn Eval> = ${bx}_item;`)
      lines.push(`    print_i32(${bx}_dyn.eval());`)
      lines.push(`    let ${bx}_slice: Box<[i32]> = vec![${int(-10, 10)}, ${int(-10, 10)}, ${int(-10, 10)}, ${int(-10, 10)}].into_boxed_slice();`)
      lines.push(`    print_usize(${bx}_slice.len());`)
      lines.push(`    print_i32(${bx}_slice.iter().copied().fold(0i32, |a, b| a.wrapping_add(b)));`)
      lines.push(`    let ${bx}_rc1 = Rc::new(Item { id: ${int(-40, 40)}, weight: ${int(1, 30)}u32, score: -2.5f64 });`)
      lines.push(`    let ${bx}_rc2 = Rc::clone(&${bx}_rc1);`)
      lines.push(`    print_usize(Rc::strong_count(&${bx}_rc1));`)
      lines.push(`    print_i32(${bx}_rc2.id.wrapping_add(${bx}_rc1.weight as i32));`)
      lines.push(`    drop(${bx}_rc2);`)
      lines.push(`    print_usize(Rc::strong_count(&${bx}_rc1));`)
      lines.push(`    print_bool(Rc::try_unwrap(${bx}_rc1).is_ok());`)
    },
    // 4: BTreeMap<i32, i32>
    () => {
      const bm = name()
      lines.push(`    let mut ${bm}: BTreeMap<i32, i32> = BTreeMap::new();`)
      const keys = Array.from({ length: int(6, 10) }, () => int(-12, 12))
      for (const k of keys) {
        lines.push(`    ${bm}.insert(${k}i32, ${int(-100, 100)}i32);`)
      }
      const probe = pick(keys)
      lines.push(`    if let Some(val) = ${bm}.get_mut(&${probe}i32) { *val = val.wrapping_add(7); }`)
      lines.push(`    *${bm}.entry(${int(-15, 15)}i32).or_insert(${int(1, 50)}i32) += 3;`)
      lines.push(`    print_bool(${bm}.contains_key(&${probe}i32));`)
      lines.push(`    print_i32(${bm}.remove(&${keys[0]}i32).unwrap_or(-1));`)
      lines.push(`    print_usize(${bm}.len());`)
      lines.push(`    for (&k, &v) in &${bm} {`)
      lines.push(`        print_i32(k);`)
      lines.push(`        print_i32(v);`)
      lines.push(`    }`)
    },
  ]

  // Run all 5 core collection recipes once, plus 1-2 extra picks.
  for (let i = 0; i < recipes.length; i += 1) recipes[i]()
  for (let i = 0; i < int(1, 2); i += 1) pick(recipes)()

  return { body: lines.join('\n'), items, abort: false, usesAlloc: true }
}

// ---------------------------------------------------------------------------- family e

function familyE() {
  const items = `
use core::cell::{Cell, RefCell};
use core::hint::black_box;
use core::num::{NonZeroI32, NonZeroU32};

#[derive(Clone, Copy, PartialEq)]
struct Record {
    a: i32,
    b: i32,
    c: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Idle(i32),
    Active { count: u32, delta: i32 },
}

struct TableEntry {
    id: NonZeroU32,
    tag: i32,
    next: Option<&'static TableEntry>,
}

static ENTRY_TAIL: TableEntry = TableEntry {
    id: NonZeroU32::new(3).unwrap(),
    tag: ${int(-50, 50)},
    next: None,
};

static ENTRY_MID: TableEntry = TableEntry {
    id: NonZeroU32::new(2).unwrap(),
    tag: ${int(-50, 50)},
    next: Some(&ENTRY_TAIL),
};

static ENTRY_HEAD: TableEntry = TableEntry {
    id: NonZeroU32::new(1).unwrap(),
    tag: ${int(-50, 50)},
    next: Some(&ENTRY_MID),
};

const NICHE_TABLE: [Option<NonZeroI32>; 4] = [
    NonZeroI32::new(${int(1, 40)}),
    None,
    NonZeroI32::new(${int(-40, -1)}),
    NonZeroI32::new(${int(41, 99)}),
];

#[inline(never)]
fn bump_record(rec: &mut Record, dx: i32, dy: u32) -> i32 {
    rec.a = rec.a.wrapping_add(dx);
    rec.b = rec.b.wrapping_sub(dx.wrapping_mul(2));
    rec.c = rec.c.wrapping_add(dy);
    rec.a.wrapping_add(rec.b)
}

#[inline(never)]
fn swap_fields(x: &mut i32, y: &mut i32) {
    let tmp = *x;
    *x = (*y).wrapping_add(1);
    *y = tmp.wrapping_sub(1);
}

#[inline(never)]
fn mutate_array(arr: &mut [i32; 4], idx: usize, val: i32) {
    arr[idx] = arr[idx].wrapping_add(val);
}

#[inline(never)]
fn flip_state(st: &mut State, step: i32) {
    *st = match *st {
        State::Idle(v) => State::Active { count: (v.unsigned_abs() & 31) + 1, delta: step },
        State::Active { count, delta } => State::Idle((count as i32).wrapping_add(delta).wrapping_add(step)),
    };
}
`
  const lines = []
  let next = 0
  const name = () => `e${next++}`

  const recipes = [
    // 0: Copy mutation isolation checks (struct, array, enum)
    () => {
      const iso = name()
      lines.push(`    let ${iso}_orig = black_box(Record { a: ${int(-50, 50)}, b: ${int(-50, 50)}, c: ${int(1, 90)}u32 });`)
      lines.push(`    let ${iso}_snap = ${iso}_orig;`)
      lines.push(`    let mut ${iso}_copy = ${iso}_orig;`)
      lines.push(`    print_i32(bump_record(&mut ${iso}_copy, ${int(-15, 15)}, ${int(1, 15)}u32));`)
      lines.push(`    print_bool(${iso}_orig == ${iso}_snap);`)
      lines.push(`    print_i32(${iso}_orig.a);`)
      lines.push(`    print_i32(${iso}_orig.b);`)
      lines.push(`    print_i32(${iso}_copy.a);`)
      lines.push(`    print_i32(${iso}_copy.b);`)
      lines.push(`    let ${iso}_arr_orig = black_box([${int(-20, 20)}i32, ${int(-20, 20)}, ${int(-20, 20)}, ${int(-20, 20)}]);`)
      lines.push(`    let mut ${iso}_arr_copy = ${iso}_arr_orig;`)
      lines.push(`    mutate_array(&mut ${iso}_arr_copy, ${int(0, 3)}, ${int(5, 25)});`)
      lines.push(`    print_i32(${iso}_arr_orig[0].wrapping_add(${iso}_arr_orig[1]).wrapping_add(${iso}_arr_orig[2]).wrapping_add(${iso}_arr_orig[3]));`)
      lines.push(`    print_i32(${iso}_arr_copy[0].wrapping_add(${iso}_arr_copy[1]).wrapping_add(${iso}_arr_copy[2]).wrapping_add(${iso}_arr_copy[3]));`)
      lines.push(`    let ${iso}_st_orig = black_box(State::Idle(${int(-30, 30)}));`)
      lines.push(`    let mut ${iso}_st_copy = ${iso}_st_orig;`)
      lines.push(`    flip_state(&mut ${iso}_st_copy, ${int(-10, 10)});`)
      lines.push(`    print_bool(${iso}_st_orig == State::Idle(${iso}_st_orig_val(${iso}_st_orig)));`)
      lines.push(`    print_bool(${iso}_st_orig == ${iso}_st_copy);`)
    },
    // 1: Disjoint &mut field reborrows + chained reborrow
    () => {
      const rb = name()
      lines.push(`    let mut ${rb} = Record { a: ${int(-60, 60)}, b: ${int(-60, 60)}, c: ${int(0, 60)}u32 };`)
      lines.push(`    {`)
      lines.push(`        let r = &mut ${rb};`)
      lines.push(`        swap_fields(&mut r.a, &mut r.b);`)
      lines.push(`        let r2 = &mut *r;`)
      lines.push(`        print_i32(bump_record(r2, ${int(-20, 20)}, ${int(1, 20)}u32));`)
      lines.push(`    }`)
      lines.push(`    print_i32(${rb}.a);`)
      lines.push(`    print_i32(${rb}.b);`)
      lines.push(`    print_u32(${rb}.c);`)
    },
    // 2: Cell and RefCell interior mutability
    () => {
      const cl = name()
      lines.push(`    let ${cl}_c1 = Cell::new(${int(-50, 50)}i32);`)
      lines.push(`    let ${cl}_c2 = Cell::new(${int(-50, 50)}i32);`)
      lines.push(`    print_i32(${cl}_c1.replace(${int(-50, 50)}));`)
      lines.push(`    ${cl}_c1.swap(&${cl}_c2);`)
      lines.push(`    print_i32(${cl}_c1.get());`)
      lines.push(`    print_i32(${cl}_c2.get());`)
      lines.push(`    let ${cl}_rc = RefCell::new(Record { a: ${int(-40, 40)}, b: ${int(-40, 40)}, c: ${int(1, 40)}u32 });`)
      lines.push(`    {`)
      lines.push(`        let mut b = ${cl}_rc.borrow_mut();`)
      lines.push(`        bump_record(&mut b, ${int(-10, 10)}, ${int(1, 10)}u32);`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let r1 = ${cl}_rc.borrow();`)
      lines.push(`        let r2 = ${cl}_rc.borrow();`)
      lines.push(`        print_i32(r1.a.wrapping_add(r2.b));`)
      lines.push(`    }`)
      lines.push(`    let ${cl}_old = ${cl}_rc.replace(Record { a: 7, b: -7, c: 9 });`)
      lines.push(`    print_i32(${cl}_old.a);`)
      lines.push(`    print_u32(${cl}_rc.borrow().c);`)
    },
    // 3: static/const tables with Option<&T> niches and NonZero + black_box
    () => {
      const st = name()
      lines.push(`    let mut ${st}_cur: Option<&'static TableEntry> = black_box(Some(&ENTRY_HEAD));`)
      lines.push(`    let mut ${st}_sum = 0i32;`)
      lines.push(`    while let Some(entry) = ${st}_cur {`)
      lines.push(`        print_u32(entry.id.get());`)
      lines.push(`        ${st}_sum = ${st}_sum.wrapping_add(entry.tag.wrapping_mul(entry.id.get() as i32));`)
      lines.push(`        ${st}_cur = black_box(entry.next);`)
      lines.push(`    }`)
      lines.push(`    print_i32(${st}_sum);`)
      lines.push(`    for slot in black_box(NICHE_TABLE) {`)
      lines.push(`        match slot {`)
      lines.push(`            Some(nz) => print_i32(nz.get()),`)
      lines.push(`            None => print_str("niche-none"),`)
      lines.push(`        }`)
      lines.push(`    }`)
    },
  ]

  // Helper used by recipe 0 without needing extra variable interpolation inside State::Idle.
  const extraHelper = `
fn state_idle_val(st: State) -> i32 {
    match st {
        State::Idle(v) => v,
        State::Active { delta, .. } => delta,
    }
}
`
  // Fix recipe 0 helper call name cleanly.
  const fullItems = items + extraHelper
  for (let i = 0; i < recipes.length; i += 1) recipes[i]()
  for (let i = 0; i < int(1, 3); i += 1) pick(recipes)()

  const body = lines.join('\n').replace(/e\d+_st_orig_val/g, 'state_idle_val')
  return { body, items: fullItems, abort: false, usesAlloc: false }
}

// ---------------------------------------------------------------------------- family f

function familyF() {
  const items = `
use alloc::string::String;

#[allow(non_snake_case)]
#[derive(Clone, Copy, PartialEq)]
struct JsTrap {
    constructor: i32,
    toString: i32,
    valueOf: i32,
    hasOwnProperty: i32,
    then: i32,
    TAG: i32,
}

#[allow(non_snake_case)]
#[inline(never)]
fn mutate_trap(t: &mut JsTrap, d: i32) -> i32 {
    t.constructor = t.constructor.wrapping_add(d);
    t.toString = t.toString.wrapping_sub(d);
    t.valueOf = t.valueOf.wrapping_mul(3).wrapping_add(1);
    t.hasOwnProperty ^= d;
    t.then = t.then.wrapping_add(t.TAG);
    t.TAG = t.TAG.wrapping_add(1);
    t.constructor
        .wrapping_add(t.toString)
        .wrapping_add(t.valueOf)
        .wrapping_add(t.hasOwnProperty)
        .wrapping_add(t.then)
        .wrapping_add(t.TAG)
}

#[derive(Clone, Copy)]
struct WideCounters {
    hi: i64,
    lo: u64,
    acc: i64,
}

#[inline(never)]
fn step_wide(c: &mut WideCounters, rounds: u32) {
    let mut i = 0u32;
    while i < rounds {
        c.hi = c.hi.wrapping_add((i as i64).wrapping_mul(9007199254740993i64));
        c.lo = c.lo.rotate_left((i & 15) + 1) ^ 0x1234_5678_9abc_def0u64;
        c.acc = c.acc.wrapping_sub(c.hi ^ (c.lo as i64));
        i += 1;
    }
}

fn classify_byte(b: u8) -> i32 {
    match b {
        b',' => 1,
        b';' => 2,
        b'\\n' => 3,
        b'\\t' => 4,
        b' ' => 5,
        b':' => 6,
        b'=' => 7,
        b'#' => 8,
        b'0'..=b'9' => 10 + ((b - b'0') as i32),
        b'a'..=b'z' => 30 + ((b - b'a') as i32),
        b'A'..=b'Z' => 60 + ((b - b'A') as i32),
        _ => -1,
    }
}

fn sparse_switch(k: i32) -> i32 {
    match k {
        -1000 => 11,
        -7 => 22,
        0 => 33,
        1 => 44,
        2 => 55,
        3 => 66,
        4 => 77,
        5 => 88,
        42 => 99,
        1024 => 111,
        _ => k.wrapping_mul(2),
    }
}
`
  const lines = []
  let next = 0
  const name = () => `f${next++}`

  const utf8Samples = [
    '  Hello, café! 🦀🚀  ',
    '\\tпривет:αβγ;日本語=€→★#42\\n',
    'Rust🦀2026 𝄞𐐷 ASCII_MiXeD!',
    '  αβγ,日本語;🦀🚀𝄞=Ok  ',
    'a,b;c:d=e#f 🦀 café 日本語',
  ]

  const recipes = [
    // 0: JS-reserved & prototype-adjacent field names
    () => {
      const jt = name()
      lines.push(`    let mut ${jt} = JsTrap {`)
      lines.push(`        constructor: ${int(-50, 50)},`)
      lines.push(`        toString: ${int(-50, 50)},`)
      lines.push(`        valueOf: ${int(-50, 50)},`)
      lines.push(`        hasOwnProperty: ${int(-50, 50)},`)
      lines.push(`        then: ${int(-50, 50)},`)
      lines.push(`        TAG: ${int(-50, 50)},`)
      lines.push(`    };`)
      lines.push(`    let ${jt}_copy = ${jt};`)
      lines.push(`    print_i32(mutate_trap(&mut ${jt}, ${int(-20, 20)}));`)
      lines.push(`    print_bool(${jt} == ${jt}_copy);`)
      lines.push(`    print_i32(${jt}_copy.constructor.wrapping_add(${jt}_copy.TAG));`)
      lines.push(`    let ${jt}_opt: Option<JsTrap> = Some(${jt});`)
      lines.push(`    if let Some(inner) = ${jt}_opt {`)
      lines.push(`        print_i32(inner.toString.wrapping_add(inner.valueOf).wrapping_add(inner.then));`)
      lines.push(`    }`)
    },
    // 1: i64/u64 fields inside structs & tight loops (i64_pair & bigint_props)
    () => {
      const wc = name()
      const hi = pick(['0', '1', '-1', '9007199254740993', '-9007199254740993', String(int(-50000, 50000))])
      const lo = pick(['0', '1', '9007199254740993', '18446744073709551615', String(int(0, 50000))])
      lines.push(`    let mut ${wc} = WideCounters { hi: ${hi}i64, lo: ${lo}u64, acc: ${int(-1000, 1000)}i64 };`)
      lines.push(`    step_wide(&mut ${wc}, ${int(4, 12)}u32);`)
      lines.push(`    print_i64(${wc}.hi);`)
      lines.push(`    print_u64(${wc}.lo);`)
      lines.push(`    print_i64(${wc}.acc);`)
      lines.push(`    let ${wc}_arr = [${wc}.hi, ${wc}.acc, (${wc}.lo as i64).wrapping_neg()];`)
      lines.push(`    let mut ${wc}_fold = 0i64;`)
      lines.push(`    for &x in &${wc}_arr {`)
      lines.push(`        ${wc}_fold = ${wc}_fold.wrapping_add(x.wrapping_shr(3)).wrapping_add(x & 0xff);`)
      lines.push(`    }`)
      lines.push(`    print_i64(${wc}_fold);`)
    },
    // 2: Multi-arm match & byte-delimiter scans (switch_lut & tag_encode)
    () => {
      const sw = name()
      const text = pick([
        'alpha,beta;gamma:12=34#end\\n\\tok ',
        '09:42=foo,bar;baz#99\\t\\n',
        'A1,B2;C3:D4=E5#F6 ',
      ])
      lines.push(`    let ${sw}_bytes = b"${text}";`)
      lines.push(`    let mut ${sw}_sum = 0i32;`)
      lines.push(`    for &b in ${sw}_bytes {`)
      lines.push(`        ${sw}_sum = ${sw}_sum.wrapping_add(classify_byte(b));`)
      lines.push(`    }`)
      lines.push(`    print_i32(${sw}_sum);`)
      const probes = [-1000, -7, 0, 1, 2, 3, 4, 5, 42, 1024, int(-20, 20)]
      lines.push(`    for k in [${probes.map((x) => `${x}i32`).join(', ')}] {`)
      lines.push(`        print_i32(sparse_switch(k));`)
      lines.push(`    }`)
    },
    // 3: UTF-8 &str / String with ASCII + multi-byte + 4-byte astral Unicode
    () => {
      const u = name()
      const sample = pick(utf8Samples)
      lines.push(`    let ${u}_raw: &str = "${sample}";`)
      lines.push(`    print_str(${u}_raw);`)
      lines.push(`    print_usize(${u}_raw.len());`)
      lines.push(`    print_usize(${u}_raw.chars().count());`)
      lines.push(`    print_str(${u}_raw.trim());`)
      lines.push(`    print_bool(${u}_raw.contains("🦀"));`)
      lines.push(`    print_bool(${u}_raw.contains("café"));`)
      lines.push(`    let mut ${u}_cp_sum = 0u32;`)
      lines.push(`    let mut ${u}_idx_sum = 0usize;`)
      lines.push(`    let mut ${u}_cut_start = 0usize;`)
      lines.push(`    let mut ${u}_cut_end = ${u}_raw.len();`)
      lines.push(`    let mut ${u}_seen = 0usize;`)
      lines.push(`    for (idx, ch) in ${u}_raw.char_indices() {`)
      lines.push(`        ${u}_cp_sum = ${u}_cp_sum.wrapping_add(ch as u32);`)
      lines.push(`        ${u}_idx_sum = ${u}_idx_sum.wrapping_add(idx);`)
      lines.push(`        if ${u}_seen == 2 { ${u}_cut_start = idx; }`)
      lines.push(`        if ${u}_seen == 6 { ${u}_cut_end = idx; }`)
      lines.push(`        ${u}_seen += 1;`)
      lines.push(`    }`)
      lines.push(`    print_u32(${u}_cp_sum);`)
      lines.push(`    print_usize(${u}_idx_sum);`)
      lines.push(`    if ${u}_cut_start <= ${u}_cut_end {`)
      lines.push(`        print_str(&${u}_raw[${u}_cut_start..${u}_cut_end]);`)
      lines.push(`    }`)
      lines.push(`    let mut ${u}_bsum = 0u32;`)
      lines.push(`    for b in ${u}_raw.bytes() { ${u}_bsum = ${u}_bsum.wrapping_add(b as u32); }`)
      lines.push(`    print_u32(${u}_bsum);`)
      lines.push(`    for part in ${u}_raw.trim().split(|c| c == ',' || c == ';' || c == ' ') {`)
      lines.push(`        print_str(part);`)
      lines.push(`    }`)
      lines.push(`    let mut ${u}_owned = String::from(${u}_raw.trim());`)
      lines.push(`    ${u}_owned.push('🦀');`)
      lines.push(`    ${u}_owned.push_str("-AbC");`)
      lines.push(`    print_str(&${u}_owned.to_ascii_lowercase());`)
      lines.push(`    print_str(&${u}_owned.to_ascii_uppercase());`)
    },
  ]

  // Exercise all 4 JS-engine / representation stress recipes on every family-f seed.
  for (let i = 0; i < recipes.length; i += 1) recipes[i]()
  pick(recipes)()

  return { body: lines.join('\n'), items, abort: false, usesAlloc: true }
}

// ---------------------------------------------------------------------------- family g

function familyG() {
  const items = `
use alloc::boxed::Box;
use alloc::collections::{BinaryHeap, LinkedList, VecDeque};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::hint::{black_box, select_unpredictable};
use core::mem::{ManuallyDrop, MaybeUninit};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Clone, Copy, PartialEq)]
struct RotEntry {
    tag: u8,
    key: u32,
    delta: i32,
    flag: bool,
}

#[inline(never)]
fn touch_opt_i32(opt: &mut Option<i32>, add: i32) -> i32 {
    let ro_len = opt.as_slice().len();
    print_usize(ro_len);
    if let [slot] = opt.as_mut_slice() {
        *slot = slot.wrapping_add(add);
    }
    opt.as_slice().first().copied().unwrap_or(-999)
}

#[inline(never)]
fn touch_opt_u8(opt: &mut Option<u8>, xor_mask: u8) -> u32 {
    let ro_len = opt.as_slice().len();
    print_usize(ro_len);
    if let [slot] = opt.as_mut_slice() {
        *slot ^= xor_mask;
    }
    opt.as_slice().first().copied().map_or(777, |b| b as u32)
}

#[inline(never)]
fn touch_opt_string(opt: &mut Option<String>, suffix: &str) {
    print_usize(opt.as_slice().len());
    if let [s] = opt.as_slice() {
        print_str(s);
    }
    if let [s] = opt.as_mut_slice() {
        s.push_str(suffix);
    }
    for s in opt.as_slice() {
        print_usize(s.len());
        print_str(s);
    }
}

#[inline(never)]
fn touch_opt_box(opt: &mut Option<Box<i32>>, mul: i32, add: i32) -> i32 {
    print_usize(opt.as_slice().len());
    if let [bx] = opt.as_mut_slice() {
        **bx = (**bx).wrapping_mul(mul).wrapping_add(add);
    }
    match opt.as_slice() {
        [bx] => **bx,
        _ => -555,
    }
}

#[inline(never)]
fn bump_pair_refs(refs: &mut [&mut (u32, i32); 5], k: u32) {
    for (idx, r) in refs.iter_mut().enumerate() {
        r.0 = r.0.wrapping_add(k.wrapping_mul((idx as u32) + 1));
        r.1 = r.1.wrapping_sub((idx as i32).wrapping_mul(7));
    }
}

struct AtomicSlot {
    active: AtomicBool,
    counter: AtomicUsize,
    bias: u32,
}

#[inline(never)]
fn step_atomic_slot(slot: &AtomicSlot, inc: usize, dec: usize, expected: usize, replacement: usize) {
    let prev_flag = slot.active.swap(!slot.active.load(Ordering::Acquire), Ordering::AcqRel);
    print_bool(prev_flag);
    print_bool(slot.active.load(Ordering::Relaxed));
    let before_add = slot.counter.fetch_add(inc, Ordering::SeqCst);
    let before_sub = slot.counter.fetch_sub(dec, Ordering::Relaxed);
    print_usize(before_add);
    print_usize(before_sub);
    let cas_ok = slot.counter.compare_exchange(
        expected,
        replacement,
        Ordering::SeqCst,
        Ordering::Relaxed,
    );
    match cas_ok {
        Ok(v) => {
            print_bool(true);
            print_usize(v);
        }
        Err(actual) => {
            print_bool(false);
            print_usize(actual);
        }
    }
    let cur = slot.counter.load(Ordering::Acquire);
    let cas_hit = slot.counter.compare_exchange(
        cur,
        cur.wrapping_add(slot.bias as usize),
        Ordering::AcqRel,
        Ordering::Relaxed,
    );
    print_bool(cas_hit.is_ok());
    slot.active.store((slot.counter.load(Ordering::Relaxed) & 1) == 0, Ordering::Release);
    print_bool(slot.active.load(Ordering::Relaxed));
    print_usize(slot.counter.load(Ordering::Relaxed));
}

struct TrackedDrop<'a> {
    id: i32,
    acc: &'a Cell<i32>,
}

impl<'a> Drop for TrackedDrop<'a> {
    fn drop(&mut self) {
        let next = self.acc.get().wrapping_mul(31).wrapping_add(self.id);
        self.acc.set(next);
        print_i32(self.id);
    }
}
`
  const lines = []
  let next = 0
  const name = () => `g${next++}`

  const utf8RetainSamples = [
    'aé🦀b→c日本語d🚀e★f123',
    'café_🦀_αβγ_→_𝄞_987_OK',
    'π=3.14🦀日本語★hello→world',
    '🚀Rusté_2026_αβ_𝄞_end!',
  ]

  const recipes = [
    // 0: Option<T>::as_slice / as_mut_slice across i32, u8, String, Box<i32>
    () => {
      const o = name()
      const i32Some = chance(0.65) ? `Some(${int(-120, 120)}i32)` : 'None'
      const u8Some = chance(0.65) ? `Some(${int(1, 250)}u8)` : 'None'
      const strSome = chance(0.65) ? `Some(String::from("${pick(['alpha', 'café', '🦀rust', 'delta'])}"))` : 'None'
      const boxSome = chance(0.65) ? `Some(Box::new(${int(-80, 80)}i32))` : 'None'
      lines.push(`    let mut ${o}_i32: Option<i32> = black_box(${i32Some});`)
      lines.push(`    print_i32(touch_opt_i32(&mut ${o}_i32, ${int(-25, 25)}));`)
      lines.push(`    let mut ${o}_i32_none: Option<i32> = black_box(None);`)
      lines.push(`    print_i32(touch_opt_i32(&mut ${o}_i32_none, 17));`)
      lines.push(`    let mut ${o}_u8: Option<u8> = black_box(${u8Some});`)
      lines.push(`    print_u32(touch_opt_u8(&mut ${o}_u8, ${int(1, 255)}u8));`)
      lines.push(`    let mut ${o}_u8_some: Option<u8> = black_box(Some(${int(0, 255)}u8));`)
      lines.push(`    print_u32(touch_opt_u8(&mut ${o}_u8_some, 0x5au8));`)
      lines.push(`    let mut ${o}_str: Option<String> = black_box(${strSome});`)
      lines.push(`    touch_opt_string(&mut ${o}_str, "-ok🦀");`)
      lines.push(`    let mut ${o}_str_none: Option<String> = black_box(None);`)
      lines.push(`    touch_opt_string(&mut ${o}_str_none, "-skip");`)
      lines.push(`    let mut ${o}_box: Option<Box<i32>> = black_box(${boxSome});`)
      lines.push(`    print_i32(touch_opt_box(&mut ${o}_box, ${int(2, 5)}, ${int(-15, 15)}));`)
      lines.push(`    let mut ${o}_box_some: Option<Box<i32>> = black_box(Some(Box::new(${int(-40, 40)}i32)));`)
      lines.push(`    print_i32(touch_opt_box(&mut ${o}_box_some, 3, -4));`)
    },
    // 1: [Cell<u32>; N]::each_ref() and [(u32, i32); N]::each_mut()
    () => {
      const a = name()
      const cVals = Array.from({ length: 5 }, () => int(1, 200))
      const pVals = Array.from({ length: 5 }, () => [int(0, 200), int(-100, 100)])
      lines.push(`    let ${a}_cells: [Cell<u32>; 5] = [${cVals.map((v) => `Cell::new(${v}u32)`).join(', ')}];`)
      lines.push(`    let ${a}_crefs: [&Cell<u32>; 5] = ${a}_cells.each_ref();`)
      lines.push(`    for (idx, cell_ref) in ${a}_crefs.iter().enumerate() {`)
      lines.push(`        cell_ref.set(cell_ref.get().wrapping_mul(3).wrapping_add((idx as u32) + ${int(1, 15)}u32));`)
      lines.push(`    }`)
      lines.push(`    ${a}_crefs[${int(0, 2)}].swap(${a}_crefs[${int(3, 4)}]);`)
      lines.push(`    let mut ${a}_csum = 0u32;`)
      lines.push(`    for (idx, c) in ${a}_cells.iter().enumerate() {`)
      lines.push(`        ${a}_csum = ${a}_csum.wrapping_add(c.get().wrapping_mul((idx as u32) + 1));`)
      lines.push(`    }`)
      lines.push(`    print_u32(${a}_csum);`)
      lines.push(`    let mut ${a}_pairs: [(u32, i32); 5] = [${pVals.map(([u, i]) => `(${u}u32, ${i}i32)`).join(', ')}];`)
      lines.push(`    {`)
      lines.push(`        let mut ${a}_prefs: [&mut (u32, i32); 5] = ${a}_pairs.each_mut();`)
      lines.push(`        bump_pair_refs(&mut ${a}_prefs, ${int(1, 19)}u32);`)
      lines.push(`    }`)
      lines.push(`    for (u, i) in ${a}_pairs {`)
      lines.push(`        print_u32(u);`)
      lines.push(`        print_i32(i);`)
      lines.push(`    }`)
    },
    // 2: slice::rotate_left / rotate_right on u8, u32, and multi-field structs
    () => {
      const r = name()
      const u8Vals = Array.from({ length: int(7, 11) }, () => int(0, 255))
      const u32Vals = Array.from({ length: int(6, 9) }, () => int(0, 50000))
      const entryCount = int(5, 8)
      lines.push(`    let mut ${r}_b = [${u8Vals.map((v) => `${v}u8`).join(', ')}];`)
      lines.push(`    ${r}_b.rotate_left(${int(0, u8Vals.length)});`)
      lines.push(`    ${r}_b[1..${u8Vals.length - 1}].rotate_right(${int(0, u8Vals.length - 2)});`)
      lines.push(`    let mut ${r}_bacc = 0u32;`)
      lines.push(`    for (i, &b) in ${r}_b.iter().enumerate() {`)
      lines.push(`        ${r}_bacc = ${r}_bacc.wrapping_mul(31).wrapping_add(b as u32).wrapping_add(i as u32);`)
      lines.push(`    }`)
      lines.push(`    print_u32(${r}_bacc);`)
      lines.push(`    let mut ${r}_u = [${u32Vals.map((v) => `${v}u32`).join(', ')}];`)
      lines.push(`    ${r}_u.rotate_right(${int(0, u32Vals.length)});`)
      lines.push(`    ${r}_u[1..${u32Vals.length}].rotate_left(${int(0, u32Vals.length - 1)});`)
      lines.push(`    let mut ${r}_uacc = 0u32;`)
      lines.push(`    for (i, &v) in ${r}_u.iter().enumerate() {`)
      lines.push(`        ${r}_uacc = ${r}_uacc.wrapping_mul(17).wrapping_add(v ^ (i as u32));`)
      lines.push(`    }`)
      lines.push(`    print_u32(${r}_uacc);`)
      lines.push(`    let mut ${r}_entries: Vec<RotEntry> = vec![`)
      for (let i = 0; i < entryCount; i += 1) {
        lines.push(`        RotEntry { tag: ${int(0, 255)}u8, key: ${int(1, 5000)}u32, delta: ${int(-200, 200)}i32, flag: ${chance(0.5)} },`)
      }
      lines.push(`    ];`)
      lines.push(`    ${r}_entries.rotate_left(${int(0, entryCount)});`)
      lines.push(`    ${r}_entries[1..${entryCount}].rotate_right(${int(0, entryCount - 1)});`)
      lines.push(`    let mut ${r}_eacc = 0i32;`)
      lines.push(`    for (i, e) in ${r}_entries.iter().enumerate() {`)
      lines.push(`        let f = if e.flag { 1i32 } else { -1i32 };`)
      lines.push(`        ${r}_eacc = ${r}_eacc.wrapping_mul(13).wrapping_add((e.tag as i32) + (e.key as i32) + e.delta.wrapping_mul(f) + (i as i32));`)
      lines.push(`    }`)
      lines.push(`    print_i32(${r}_eacc);`)
    },
    // 3: VecDeque<T> (push/pop front/back, make_contiguous, rotate_left, retain_mut, extend_from_within, truncate)
    () => {
      const dq = name()
      lines.push(`    let mut ${dq}: VecDeque<i32> = VecDeque::with_capacity(4);`)
      for (let i = 0; i < int(4, 7); i += 1) {
        if (chance(0.5)) {
          lines.push(`    ${dq}.push_front(${int(-80, 80)}i32);`)
        } else {
          lines.push(`    ${dq}.push_back(${int(-80, 80)}i32);`)
        }
      }
      lines.push(`    print_i32(${dq}.pop_front().unwrap_or(-1));`)
      lines.push(`    print_i32(${dq}.pop_back().unwrap_or(-2));`)
      lines.push(`    ${dq}.push_front(${int(-50, 50)}i32);`)
      lines.push(`    ${dq}.push_back(${int(-50, 50)}i32);`)
      lines.push(`    if !${dq}.is_empty() {`)
      lines.push(`        let rot = ${int(0, 12)}usize % ${dq}.len();`)
      lines.push(`        ${dq}.rotate_left(rot);`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let contig = ${dq}.make_contiguous();`)
      lines.push(`        if let Some(first) = contig.first_mut() { *first = first.wrapping_add(${int(1, 25)}); }`)
      lines.push(`        print_usize(contig.len());`)
      lines.push(`    }`)
      lines.push(`    ${dq}.retain_mut(|v| { *v = v.wrapping_add(${int(-9, 9)}); *v % 5 != 0 });`)
      lines.push(`    if ${dq}.len() >= 3 {`)
      lines.push(`        let end = ${dq}.len() - 1;`)
      lines.push(`        ${dq}.extend_from_within(1..end);`)
      lines.push(`    }`)
      lines.push(`    ${dq}.truncate(${int(3, 6)});`)
      lines.push(`    print_usize(${dq}.len());`)
      lines.push(`    for &v in &${dq} { print_i32(v); }`)
    },
    // 4: BinaryHeap<T> & LinkedList<T>
    () => {
      const hl = name()
      const heapVals = Array.from({ length: int(6, 10) }, () => int(-100, 100))
      lines.push(`    let mut ${hl}_heap: BinaryHeap<i32> = BinaryHeap::new();`)
      for (const v of heapVals) {
        lines.push(`    ${hl}_heap.push(${v}i32);`)
      }
      lines.push(`    print_i32(${hl}_heap.pop().unwrap_or(0));`)
      lines.push(`    if let Some(mut top) = ${hl}_heap.peek_mut() {`)
      lines.push(`        *top = top.wrapping_sub(${int(5, 45)});`)
      lines.push(`    }`)
      lines.push(`    ${hl}_heap.push(${int(-60, 120)}i32);`)
      lines.push(`    let ${hl}_sorted = ${hl}_heap.into_sorted_vec();`)
      lines.push(`    print_usize(${hl}_sorted.len());`)
      lines.push(`    for v in ${hl}_sorted { print_i32(v); }`)

      lines.push(`    let mut ${hl}_l1: LinkedList<i32> = LinkedList::new();`)
      lines.push(`    let mut ${hl}_l2: LinkedList<i32> = LinkedList::new();`)
      for (let i = 0; i < int(4, 6); i += 1) {
        lines.push(`    ${hl}_l1.${chance(0.5) ? 'push_front' : 'push_back'}(${int(-50, 50)}i32);`)
      }
      for (let i = 0; i < int(3, 5); i += 1) {
        lines.push(`    ${hl}_l2.${chance(0.5) ? 'push_front' : 'push_back'}(${int(-50, 50)}i32);`)
      }
      lines.push(`    let ${hl}_mid = ${hl}_l1.len() / 2;`)
      lines.push(`    let mut ${hl}_tail = ${hl}_l1.split_off(${hl}_mid);`)
      lines.push(`    ${hl}_l2.append(&mut ${hl}_tail);`)
      lines.push(`    ${hl}_l2.append(&mut ${hl}_l1);`)
      lines.push(`    print_usize(${hl}_l2.len());`)
      lines.push(`    for &v in ${hl}_l2.iter().rev() { print_i32(v); }`)
    },
    // 5: String::retain with multi-byte UTF-8 characters
    () => {
      const sr = name()
      const sample = pick(utf8RetainSamples)
      const mod = int(2, 5)
      const skip = int(0, mod - 1)
      lines.push(`    let mut ${sr} = String::from("${sample}");`)
      lines.push(`    ${sr}.retain(|c| c != 'é' && ((c as u32) % ${mod} != ${skip} || c == '🦀'));`)
      lines.push(`    print_str(&${sr});`)
      lines.push(`    print_usize(${sr}.len());`)
      lines.push(`    print_usize(${sr}.chars().count());`)
      lines.push(`    ${sr}.push_str("→★é𝄞");`)
      lines.push(`    ${sr}.retain(|c| !c.is_ascii_digit() && c != '→');`)
      lines.push(`    print_str(&${sr});`)
      lines.push(`    let mut ${sr}_bsum = 0u32;`)
      lines.push(`    for b in ${sr}.as_bytes() { ${sr}_bsum = ${sr}_bsum.wrapping_add(*b as u32); }`)
      lines.push(`    print_u32(${sr}_bsum);`)
    },
    // 6: AtomicBool and AtomicUsize stored inside struct fields
    () => {
      const at = name()
      const initVal = int(10, 200)
      lines.push(`    let ${at}_local = AtomicSlot {`)
      lines.push(`        active: AtomicBool::new(${chance(0.5)}),`)
      lines.push(`        counter: AtomicUsize::new(${initVal}usize),`)
      lines.push(`        bias: ${int(1, 30)}u32,`)
      lines.push(`    };`)
      lines.push(`    step_atomic_slot(&${at}_local, ${int(1, 20)}usize, ${int(0, 9)}usize, ${initVal + int(0, 5)}usize, ${int(300, 400)}usize);`)
      lines.push(`    let ${at}_boxed = Box::new(AtomicSlot {`)
      lines.push(`        active: AtomicBool::new(${chance(0.5)}),`)
      lines.push(`        counter: AtomicUsize::new(${int(20, 150)}usize),`)
      lines.push(`        bias: ${int(2, 25)}u32,`)
      lines.push(`    });`)
      lines.push(`    step_atomic_slot(&${at}_boxed, ${int(3, 17)}usize, ${int(1, 10)}usize, 9999usize, 500usize);`)
    },
    // 7: ManuallyDrop + MaybeUninit + select_unpredictable with Drop counters
    () => {
      const mm = name()
      const base = int(100, 400)
      lines.push(`    let ${mm}_acc = Cell::new(0i32);`)
      lines.push(`    {`)
      lines.push(`        let mut ${mm}_md = ManuallyDrop::new(TrackedDrop { id: ${base}, acc: &${mm}_acc });`)
      lines.push(`        ${mm}_md.id = ${mm}_md.id.wrapping_add(${int(1, 9)});`)
      lines.push(`        print_i32(${mm}_md.id);`)
      lines.push(`        unsafe { ManuallyDrop::drop(&mut ${mm}_md); }`)
      lines.push(`        let ${mm}_md2 = ManuallyDrop::new(TrackedDrop { id: ${base + 20}, acc: &${mm}_acc });`)
      lines.push(`        let ${mm}_inner = ManuallyDrop::into_inner(${mm}_md2);`)
      lines.push(`        print_i32(${mm}_inner.id);`)
      lines.push(`        let mut ${mm}_mu: MaybeUninit<TrackedDrop<'_>> = MaybeUninit::uninit();`)
      lines.push(`        ${mm}_mu.write(TrackedDrop { id: ${base + 30}, acc: &${mm}_acc });`)
      lines.push(`        let ${mm}_init = unsafe { ${mm}_mu.assume_init() };`)
      lines.push(`        print_i32(${mm}_init.id);`)
      lines.push(`        let mut ${mm}_arr: [MaybeUninit<i32>; 4] = [const { MaybeUninit::uninit() }; 4];`)
      for (let i = 0; i < 4; i += 1) {
        lines.push(`        ${mm}_arr[${i}].write(${int(-50, 50)}i32);`)
      }
      lines.push(`        let mut ${mm}_asum = 0i32;`)
      lines.push(`        for elem in ${mm}_arr { ${mm}_asum = ${mm}_asum.wrapping_add(unsafe { elem.assume_init() }); }`)
      lines.push(`        print_i32(${mm}_asum);`)
      lines.push(`        let ${mm}_sel_i32 = select_unpredictable(black_box(${chance(0.5)}), ${int(-90, 90)}i32, ${int(-90, 90)}i32);`)
      lines.push(`        print_i32(${mm}_sel_i32);`)
      lines.push(`        let ${mm}_sel_u64 = select_unpredictable(black_box(${chance(0.5)}), ${int(1, 50000)}u64, 9007199254740993u64);`)
      lines.push(`        print_u64(${mm}_sel_u64);`)
      lines.push(`        let ${mm}_sel_drop = select_unpredictable(`)
      lines.push(`            black_box(${chance(0.5)}),`)
      lines.push(`            TrackedDrop { id: ${base + 40}, acc: &${mm}_acc },`)
      lines.push(`            TrackedDrop { id: ${base + 50}, acc: &${mm}_acc },`)
      lines.push(`        );`)
      lines.push(`        print_i32(${mm}_sel_drop.id);`)
      lines.push(`    }`)
      lines.push(`    print_i32(${mm}_acc.get());`)
    },
  ]

  // Run every family-g subsystem at least once, plus 1-2 extra random recipes.
  for (let i = 0; i < recipes.length; i += 1) recipes[i]()
  for (let i = 0; i < int(1, 2); i += 1) pick(recipes)()

  return {
    body: lines.join('\n'),
    items,
    abort: false,
    usesAlloc: true,
    crateAttrs: '#![feature(deque_extend_front)]\n',
  }
}

// ---------------------------------------------------------------------------- family h

function familyH() {
  const items = `
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::hint::black_box;
use core::net::Ipv6Addr;
use core::num::NonZero;
use core::panic::Location;
use core::pin::{Pin, pin};
use core::task::{Context, Poll, Waker};

trait BaseMetric {
    fn base_val(&self) -> i32;
    fn kind_name(&self) -> &'static str;
}

trait MidMetric: BaseMetric {
    fn mid_val(&self) -> i32;
}

trait SubMetric: MidMetric {
    fn sub_val(&self) -> i32;
}

struct AlphaNode {
    a: i32,
    b: u32,
}

impl BaseMetric for AlphaNode {
    fn base_val(&self) -> i32 {
        self.a.wrapping_add(self.b as i32)
    }
    fn kind_name(&self) -> &'static str {
        "alpha"
    }
}

impl MidMetric for AlphaNode {
    fn mid_val(&self) -> i32 {
        self.a.wrapping_mul(3).wrapping_sub(self.b as i32)
    }
}

impl SubMetric for AlphaNode {
    fn sub_val(&self) -> i32 {
        self.base_val() ^ self.mid_val()
    }
}

struct BetaNode {
    x: i32,
    y: i32,
    tag: u8,
}

impl BaseMetric for BetaNode {
    fn base_val(&self) -> i32 {
        self.x.wrapping_sub(self.y).wrapping_add(self.tag as i32)
    }
    fn kind_name(&self) -> &'static str {
        "beta"
    }
}

impl MidMetric for BetaNode {
    fn mid_val(&self) -> i32 {
        self.x.wrapping_mul(2).wrapping_add(self.y)
    }
}

impl SubMetric for BetaNode {
    fn sub_val(&self) -> i32 {
        self.mid_val().wrapping_add(self.tag as i32)
    }
}

impl Drop for BetaNode {
    fn drop(&mut self) {
        print_i32(self.tag as i32);
    }
}

#[inline(never)]
fn upcast_ref_to_mid(s: &dyn SubMetric) -> &dyn MidMetric {
    s
}

#[inline(never)]
fn upcast_ref_to_base(m: &dyn MidMetric) -> &dyn BaseMetric {
    m
}

#[inline(never)]
fn upcast_box_to_base(s: Box<dyn SubMetric>) -> Box<dyn BaseMetric> {
    s
}

#[inline(never)]
fn upcast_rc_to_base(s: Rc<dyn SubMetric>) -> Rc<dyn BaseMetric> {
    s
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct BytePair {
    a: u8,
    b: u8,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct ByteBlock {
    head: [BytePair; 4],
    tail: [u8; 8],
}

#[inline(never)]
fn hash_byte_block(b: &ByteBlock) -> u32 {
    let mut acc = 0x811c_9dc5u32;
    for pair in b.head {
        acc = acc.wrapping_mul(16777619) ^ (pair.a as u32);
        acc = acc.wrapping_mul(16777619) ^ (pair.b as u32);
    }
    for byte in b.tail {
        acc = acc.wrapping_mul(16777619) ^ (byte as u32);
    }
    acc
}

struct YieldSteps {
    remaining: u32,
    acc: i32,
    step: i32,
}

impl Future for YieldSteps {
    type Output = i32;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<i32> {
        if self.remaining == 0 {
            Poll::Ready(self.acc)
        } else {
            self.remaining -= 1;
            self.acc = self.acc.wrapping_mul(3).wrapping_add(self.step);
            Poll::Pending
        }
    }
}

struct PairPoll<F1, F2> {
    f1: F1,
    f2: F2,
    v1: Option<i32>,
    v2: Option<i32>,
}

impl<F1, F2> Future for PairPoll<F1, F2>
where
    F1: Future<Output = i32> + Unpin,
    F2: Future<Output = i32> + Unpin,
{
    type Output = i32;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<i32> {
        let this = self.get_mut();
        if this.v1.is_none() {
            if let Poll::Ready(v) = Pin::new(&mut this.f1).poll(cx) {
                this.v1 = Some(v);
            }
        }
        if this.v2.is_none() {
            if let Poll::Ready(v) = Pin::new(&mut this.f2).poll(cx) {
                this.v2 = Some(v);
            }
        }
        match (this.v1, this.v2) {
            (Some(a), Some(b)) => Poll::Ready(a.wrapping_add(b)),
            _ => Poll::Pending,
        }
    }
}

#[inline(never)]
fn drive_future<F: Future<Output = i32>>(fut: Pin<&mut F>) -> i32 {
    let mut fut = fut;
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut polls = 0u32;
    loop {
        polls += 1;
        match fut.as_mut().poll(&mut cx) {
            Poll::Pending => {}
            Poll::Ready(v) => {
                print_u32(polls);
                return v;
            }
        }
    }
}

trait CallerProbe {
    #[track_caller]
    fn caller_sig(&self, salt: i32) -> i32 {
        let loc = Location::caller();
        print_bool(loc.file().ends_with("prog.rs"));
        (loc.line() as i32).wrapping_mul(17).wrapping_add(loc.column() as i32).wrapping_add(salt)
    }

    #[track_caller]
    fn caller_line(&self) -> u32;
}

impl CallerProbe for AlphaNode {
    #[track_caller]
    fn caller_line(&self) -> u32 {
        Location::caller().line().wrapping_add(self.b & 7)
    }
}

impl CallerProbe for BetaNode {
    #[track_caller]
    fn caller_line(&self) -> u32 {
        Location::caller().line().wrapping_add(self.tag as u32)
    }
}

#[track_caller]
fn forward_inner<T: CallerProbe>(item: &T, salt: i32) -> i32 {
    item.caller_sig(salt).wrapping_add(item.caller_line() as i32)
}

#[track_caller]
fn forward_outer<T: CallerProbe>(item: &T, salt: i32) -> i32 {
    forward_inner(item, salt.wrapping_add(3))
}
`
  const lines = []
  let next = 0
  const name = () => `h${next++}`

  const textSamples = [
    'hello-café-🦀-mires',
    'alpha:日本語:🚀:end',
    'rust_2026_αβγ_𝄞',
    'slice-é-★-ok',
  ]

  const recipes = [
    // 0: Supertrait dyn upcasting (&dyn, Box<dyn>, Rc<dyn>)
    () => {
      const u = name()
      lines.push(`    let ${u}_a = AlphaNode { a: ${int(-60, 60)}, b: ${int(1, 80)}u32 };`)
      lines.push(`    let ${u}_b = BetaNode { x: ${int(-60, 60)}, y: ${int(-60, 60)}, tag: ${int(10, 99)}u8 };`)
      lines.push(`    let ${u}_sub_a: &dyn SubMetric = &${u}_a;`)
      lines.push(`    let ${u}_mid_a: &dyn MidMetric = upcast_ref_to_mid(${u}_sub_a);`)
      lines.push(`    let ${u}_base_a: &dyn BaseMetric = upcast_ref_to_base(${u}_mid_a);`)
      lines.push(`    print_i32(${u}_sub_a.sub_val());`)
      lines.push(`    print_i32(${u}_mid_a.mid_val());`)
      lines.push(`    print_i32(${u}_base_a.base_val());`)
      lines.push(`    print_str(${u}_base_a.kind_name());`)
      lines.push(`    let ${u}_box_sub: Box<dyn SubMetric> = Box::new(BetaNode { x: ${int(-50, 50)}, y: ${int(-50, 50)}, tag: ${int(100, 199)}u8 });`)
      lines.push(`    print_i32(${u}_box_sub.sub_val());`)
      lines.push(`    let ${u}_box_base: Box<dyn BaseMetric> = upcast_box_to_base(${u}_box_sub);`)
      lines.push(`    print_i32(${u}_box_base.base_val());`)
      lines.push(`    print_str(${u}_box_base.kind_name());`)
      lines.push(`    let ${u}_rc_sub: Rc<dyn SubMetric> = Rc::new(BetaNode { x: ${int(-50, 50)}, y: ${int(-50, 50)}, tag: ${int(200, 250)}u8 });`)
      lines.push(`    let ${u}_rc_sub2 = Rc::clone(&${u}_rc_sub);`)
      lines.push(`    let ${u}_rc_base: Rc<dyn BaseMetric> = upcast_rc_to_base(${u}_rc_sub);`)
      lines.push(`    print_usize(Rc::strong_count(&${u}_rc_base));`)
      lines.push(`    print_i32(${u}_rc_base.base_val().wrapping_add(${u}_rc_sub2.mid_val()));`)
      lines.push(`    let ${u}_vec: Vec<Box<dyn BaseMetric>> = vec![`)
      lines.push(`        ${u}_box_base,`)
      lines.push(`        upcast_box_to_base(Box::new(AlphaNode { a: ${int(-30, 30)}, b: ${int(1, 30)}u32 })),`)
      lines.push(`    ];`)
      lines.push(`    for item in &${u}_vec {`)
      lines.push(`        print_str(item.kind_name());`)
      lines.push(`        print_i32(item.base_val());`)
      lines.push(`    }`)
      lines.push(`    drop(${u}_rc_sub2);`)
      lines.push(`    print_usize(Rc::strong_count(&${u}_rc_base));`)
      lines.push(`    drop(${u}_rc_base);`)
      lines.push(`    drop(${u}_vec);`)
      lines.push(`    drop(${u}_b);`)
    },
    // 1: Rc<str>, Arc<str>, Rc<[u8]>, Box<str>
    () => {
      const s = name()
      const t1 = pick(textSamples)
      const t2 = pick(textSamples)
      const bytes = Array.from({ length: int(6, 10) }, () => int(1, 250))
      lines.push(`    let ${s}_rc1: Rc<str> = Rc::from("${t1}");`)
      lines.push(`    let ${s}_rc2 = Rc::clone(&${s}_rc1);`)
      lines.push(`    let mut ${s}_owned = String::from("${t2}");`)
      lines.push(`    ${s}_owned.push_str("-ext");`)
      lines.push(`    let ${s}_rc3: Rc<str> = Rc::from(${s}_owned.as_str());`)
      lines.push(`    print_usize(Rc::strong_count(&${s}_rc1));`)
      lines.push(`    print_bool(${s}_rc1 == ${s}_rc2);`)
      lines.push(`    print_bool(${s}_rc1 == ${s}_rc3);`)
      lines.push(`    print_str(&${s}_rc2);`)
      lines.push(`    print_str(&${s}_rc3);`)
      lines.push(`    let ${s}_arc1: Arc<str> = Arc::from(${s}_owned.as_str());`)
      lines.push(`    let ${s}_arc2 = Arc::clone(&${s}_arc1);`)
      lines.push(`    let ${s}_arc3: Arc<str> = Arc::from("${t1}");`)
      lines.push(`    print_usize(Arc::strong_count(&${s}_arc1));`)
      lines.push(`    print_bool(Arc::ptr_eq(&${s}_arc1, &${s}_arc2));`)
      lines.push(`    print_bool(Arc::ptr_eq(&${s}_arc1, &${s}_arc3));`)
      lines.push(`    print_bool(&*${s}_arc1 == &*${s}_rc3);`)
      lines.push(`    print_usize(${s}_arc2.len());`)
      lines.push(`    let ${s}_rcb1: Rc<[u8]> = Rc::from(&[${bytes.map((b) => `${b}u8`).join(', ')}][..]);`)
      lines.push(`    let ${s}_rcb2 = Rc::clone(&${s}_rcb1);`)
      lines.push(`    print_usize(Rc::strong_count(&${s}_rcb1));`)
      lines.push(`    print_u32(${s}_rcb2[1..${bytes.length - 1}].iter().map(|&b| b as u32).sum::<u32>());`)
      lines.push(`    let ${s}_bstr: Box<str> = ${s}_owned.into_boxed_str();`)
      lines.push(`    let ${s}_bstr2: Box<str> = Box::from(&*${s}_rc1);`)
      lines.push(`    print_bool(${s}_bstr.len() > 0);`)
      lines.push(`    print_str(&${s}_bstr);`)
      lines.push(`    print_str(&${s}_bstr2);`)
      lines.push(`    let mut ${s}_back = ${s}_bstr.into_string();`)
      lines.push(`    ${s}_back.push('!');`)
      lines.push(`    print_str(&${s}_back);`)
      lines.push(`    drop(${s}_rc2);`)
      lines.push(`    print_usize(Rc::strong_count(&${s}_rc1));`)
      lines.push(`    drop(${s}_arc2);`)
      lines.push(`    print_usize(Arc::strong_count(&${s}_arc1));`)
    },
    // 2: Nested zero-padding #[repr(C)] POD byte views + Ipv6Addr + NonZero<char> + u32::from_ne_bytes
    () => {
      const p = name()
      const pairs = Array.from({ length: 4 }, () => [int(0, 255), int(0, 255)])
      const tail = Array.from({ length: 8 }, () => int(0, 255))
      const xorMask = int(1, 255)
      const word = int(0, 0x7fff_ffff)
      lines.push(`    let mut ${p}_blk = ByteBlock {`)
      lines.push(`        head: [${pairs.map(([a, b]) => `BytePair { a: ${a}u8, b: ${b}u8 }`).join(', ')}],`)
      lines.push(`        tail: [${tail.map((v) => `${v}u8`).join(', ')}],`)
      lines.push(`    };`)
      lines.push(`    print_u32(hash_byte_block(&${p}_blk));`)
      lines.push(`    {`)
      lines.push(`        let ro: &[u8] = unsafe {`)
      lines.push(`            core::slice::from_raw_parts((&${p}_blk as *const ByteBlock).cast::<u8>(), core::mem::size_of::<ByteBlock>())`)
      lines.push(`        };`)
      lines.push(`        print_usize(ro.len());`)
      lines.push(`        let w0 = u32::from_ne_bytes([ro[0], ro[1], ro[2], ro[3]]);`)
      lines.push(`        let w1 = u32::from_ne_bytes([ro[8], ro[9], ro[10], ro[11]]);`)
      lines.push(`        print_u32(w0 ^ w1);`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let rw: &mut [u8] = unsafe {`)
      lines.push(`            core::slice::from_raw_parts_mut((&mut ${p}_blk as *mut ByteBlock).cast::<u8>(), core::mem::size_of::<ByteBlock>())`)
      lines.push(`        };`)
      lines.push(`        for (i, byte) in rw.iter_mut().enumerate() {`)
      lines.push(`            *byte = byte.wrapping_add(i as u8) ^ ${xorMask}u8;`)
      lines.push(`        }`)
      lines.push(`        let ne = (${word}u32).to_ne_bytes();`)
      lines.push(`        rw[4..8].copy_from_slice(&ne);`)
      lines.push(`        rw.rotate_left(${int(1, 15)});`)
      lines.push(`    }`)
      lines.push(`    print_u32(hash_byte_block(&${p}_blk));`)
      lines.push(`    let ${p}_octets: [u8; 16] = unsafe {`)
      lines.push(`        let s = core::slice::from_raw_parts((&${p}_blk as *const ByteBlock).cast::<u8>(), 16);`)
      lines.push(`        [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]`)
      lines.push(`    };`)
      lines.push(`    let ${p}_ip = Ipv6Addr::from(${p}_octets);`)
      lines.push(`    print_bool(${p}_ip.is_loopback());`)
      lines.push(`    print_bool(${p}_ip.is_multicast());`)
      lines.push(`    print_bool(Ipv6Addr::LOCALHOST.is_loopback());`)
      lines.push(`    print_u128(u128::from(${p}_ip));`)
      lines.push(`    for seg in ${p}_ip.segments() { print_u32(seg as u32); }`)
      lines.push(`    let ${p}_nzc: [Option<NonZero<char>>; 4] = [`)
      lines.push(`        NonZero::new('A'),`)
      lines.push(`        NonZero::new('\\0'),`)
      lines.push(`        NonZero::new('🦀'),`)
      lines.push(`        NonZero::new('é'),`)
      lines.push(`    ];`)
      lines.push(`    for slot in black_box(${p}_nzc) {`)
      lines.push(`        match slot {`)
      lines.push(`            Some(ch) => print_u32(ch.get() as u32),`)
      lines.push(`            None => print_str("nz-char-none"),`)
      lines.push(`        }`)
      lines.push(`    }`)
    },
    // 3: core::future::Future manual single-step polling state machines (async blocks + combinators)
    () => {
      const f = name()
      const steps1 = int(1, 5)
      const steps2 = int(1, 5)
      const steps3 = int(0, 4)
      const init1 = int(-30, 30)
      const init2 = int(-30, 30)
      const step1 = int(-15, 15)
      const step2 = int(-15, 15)
      lines.push(`    let ${f}_pair = pin!(PairPoll {`)
      lines.push(`        f1: YieldSteps { remaining: ${steps1}u32, acc: ${init1}i32, step: ${step1}i32 },`)
      lines.push(`        f2: YieldSteps { remaining: ${steps2}u32, acc: ${init2}i32, step: ${step2}i32 },`)
      lines.push(`        v1: None,`)
      lines.push(`        v2: None,`)
      lines.push(`    });`)
      lines.push(`    print_i32(drive_future(${f}_pair));`)
      lines.push(`    let ${f}_seed = black_box(${int(-40, 40)}i32);`)
      lines.push(`    let ${f}_async = pin!(async move {`)
      lines.push(`        let first = YieldSteps { remaining: ${steps1}u32, acc: ${f}_seed, step: ${step1}i32 }.await;`)
      lines.push(`        let second = YieldSteps { remaining: ${steps3}u32, acc: first.wrapping_add(7), step: ${step2}i32 }.await;`)
      lines.push(`        first.wrapping_mul(2).wrapping_add(second)`)
      lines.push(`    });`)
      lines.push(`    print_i32(drive_future(${f}_async));`)
      lines.push(`    let mut ${f}_boxed: Pin<Box<dyn Future<Output = i32>>> = Box::pin(async move {`)
      lines.push(`        let x = YieldSteps { remaining: ${steps2}u32, acc: ${init1}i32, step: 5i32 }.await;`)
      lines.push(`        x.wrapping_sub(${init2}i32)`)
      lines.push(`    });`)
      lines.push(`    let ${f}_waker = Waker::noop();`)
      lines.push(`    let mut ${f}_cx = Context::from_waker(${f}_waker);`)
      lines.push(`    let mut ${f}_polls = 0u32;`)
      lines.push(`    loop {`)
      lines.push(`        ${f}_polls += 1;`)
      lines.push(`        if let Poll::Ready(res) = ${f}_boxed.as_mut().poll(&mut ${f}_cx) {`)
      lines.push(`            print_u32(${f}_polls);`)
      lines.push(`            print_i32(res);`)
      lines.push(`            break;`)
      lines.push(`        }`)
      lines.push(`    }`)
    },
    // 4: Safe #[track_caller] forwarding chains across generics and trait methods
    () => {
      const tc = name()
      lines.push(`    let ${tc}_a = AlphaNode { a: ${int(-20, 20)}, b: ${int(0, 30)}u32 };`)
      lines.push(`    let ${tc}_b = BetaNode { x: ${int(-20, 20)}, y: ${int(-20, 20)}, tag: ${int(1, 50)}u8 };`)
      lines.push(`    print_i32(forward_outer(&${tc}_a, ${int(-15, 15)}));`)
      lines.push(`    print_i32(forward_outer(&${tc}_b, ${int(-15, 15)}));`)
      lines.push(`    print_u32(${tc}_a.caller_line());`)
      lines.push(`    print_u32(${tc}_b.caller_line());`)
      lines.push(`    let ${tc}_dyn_a: &dyn CallerProbe = &${tc}_a;`)
      lines.push(`    let ${tc}_dyn_b: &dyn CallerProbe = &${tc}_b;`)
      lines.push(`    print_i32(${tc}_dyn_a.caller_sig(${int(-10, 10)}));`)
      lines.push(`    print_i32(${tc}_dyn_b.caller_sig(${int(-10, 10)}));`)
      lines.push(`    print_u32(${tc}_dyn_a.caller_line());`)
      lines.push(`    print_u32(${tc}_dyn_b.caller_line());`)
    },
  ]

  // Run every family-h subsystem at least once, plus 1-2 extra random recipes.
  for (let i = 0; i < recipes.length; i += 1) recipes[i]()
  for (let i = 0; i < int(1, 2); i += 1) pick(recipes)()

  return { body: lines.join('\n'), items, abort: false, usesAlloc: true }
}

// ---------------------------------------------------------------------------- family i

function familyI() {
  const items = `
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;
use core::marker::PhantomData;
use core::mem::{self, MaybeUninit};
use core::ptr;
use core::slice;
use core::str::FromStr;
use core::sync::atomic::{AtomicUsize, Ordering};

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct TaggedRec {
    id: u32,
    weight: i32,
    stamp: i64,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct ElemPair {
    key: u32,
    val: i32,
}

#[inline(never)]
fn pack_tag<T>(p: *mut T, tag: usize) -> usize {
    (p as usize) | tag
}

#[inline(never)]
fn unpack_tag(tagged: usize, mask: usize) -> usize {
    tagged & mask
}

#[inline(never)]
fn unpack_ptr<T>(tagged: usize, mask: usize) -> *mut T {
    (tagged & !mask) as *mut T
}

#[inline(never)]
fn ranges_disjoint(a_base: usize, a_bytes: usize, b_base: usize, b_bytes: usize) -> bool {
    a_base.saturating_add(a_bytes) <= b_base || b_base.saturating_add(b_bytes) <= a_base
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct PodPair(u16, u16);

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct PodQuad([i32; 4]);

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Arr2<T>(T, T);

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Arr4<T>(Arr2<T>, Arr2<T>);

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct AlignedBytes16([u8; 16]);

#[repr(u8)]
#[derive(Clone, Copy, PartialEq)]
enum TagByte {
    A = b'A',
    B = b'B',
    C = b'C',
    D = b'D',
    X = 0x58,
    Z = 0x7a,
}

#[repr(transparent)]
#[derive(Clone, Copy)]
struct TinyCode([TagByte; 4]);

#[repr(C)]
#[derive(Clone, Copy)]
struct TagFrame {
    head: TagByte,
    body: [TagByte; 3],
    tail: TagByte,
}

fn tag_byte_score(t: TagByte) -> u32 {
    match t {
        TagByte::A => 11,
        TagByte::B => 22,
        TagByte::C => 33,
        TagByte::D => 44,
        TagByte::X => 55,
        TagByte::Z => 66,
    }
}

#[inline(never)]
fn str_sub_offset(base: &str, sub: &str) -> usize {
    (sub.as_ptr() as usize) - (base.as_ptr() as usize)
}

#[inline(never)]
fn str_sub_offset_from(base: &str, sub: &str) -> i32 {
    unsafe { sub.as_ptr().offset_from(base.as_ptr()) as i32 }
}

static TREE_DROPS: AtomicUsize = AtomicUsize::new(0);

enum Tree {
    Leaf(i32),
    Node {
        val: i32,
        left: Option<Box<Tree>>,
        right: Option<Box<Tree>>,
    },
}

impl Drop for Tree {
    fn drop(&mut self) {
        let weight = match self {
            Tree::Leaf(v) => ((v.unsigned_abs() & 7) as usize) + 1,
            Tree::Node { val, .. } => ((val.unsigned_abs() & 3) as usize) + 1,
        };
        TREE_DROPS.fetch_add(weight, Ordering::Relaxed);
    }
}

#[inline(never)]
fn build_deep_tree(depth: u32, seed: u32) -> Tree {
    if depth == 0 {
        return Tree::Leaf(((seed & 0x3ff) as i32).wrapping_mul(3).wrapping_sub(7));
    }
    let next_seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    let val = (((seed >> 8) & 0x3ff) as i32) - 512;
    let go_left = (seed & 1) == 0;
    let deep_child = Some(Box::new(build_deep_tree(depth - 1, next_seed)));
    let side_child = if (seed & 6) == 2 {
        Some(Box::new(Tree::Leaf(val.wrapping_neg())))
    } else if depth > 4 && (seed & 15) == 0 {
        Some(Box::new(build_deep_tree(2, next_seed ^ 0x5a5au32)))
    } else {
        None
    };
    if go_left {
        Tree::Node { val, left: deep_child, right: side_child }
    } else {
        Tree::Node { val, left: side_child, right: deep_child }
    }
}

#[inline(never)]
fn tree_depth(t: &Tree) -> u32 {
    match t {
        Tree::Leaf(_) => 0,
        Tree::Node { left, right, .. } => {
            let ld = left.as_deref().map_or(0, |c| tree_depth(c) + 1);
            let rd = right.as_deref().map_or(0, |c| tree_depth(c) + 1);
            if ld > rd { ld } else { rd }
        }
    }
}

#[inline(never)]
fn tree_sum(t: &Tree) -> i32 {
    match t {
        Tree::Leaf(v) => *v,
        Tree::Node { val, left, right } => {
            let ls = left.as_deref().map_or(0, tree_sum);
            let rs = right.as_deref().map_or(0, tree_sum);
            val.wrapping_add(ls.wrapping_mul(3)).wrapping_add(rs.wrapping_mul(5))
        }
    }
}

#[inline(never)]
fn tree_mutate(t: &mut Tree, delta: i32, flip_mod: i32) {
    match t {
        Tree::Leaf(v) => {
            *v = v.wrapping_add(delta);
        }
        Tree::Node { val, left, right } => {
            *val = val.wrapping_add(delta);
            if flip_mod != 0 && (*val % flip_mod == 0) {
                mem::swap(left, right);
            }
            if let Some(c) = left.as_deref_mut() {
                tree_mutate(c, delta.wrapping_add(1), flip_mod);
            }
            if let Some(c) = right.as_deref_mut() {
                tree_mutate(c, delta.wrapping_sub(1), flip_mod);
            }
        }
    }
}

#[inline(never)]
fn tree_collect_set(t: &Tree, out: &mut BTreeSet<i32>) {
    match t {
        Tree::Leaf(v) => {
            out.insert(*v);
        }
        Tree::Node { val, left, right } => {
            out.insert(*val);
            if let Some(c) = left.as_deref() {
                tree_collect_set(c, out);
            }
            if let Some(c) = right.as_deref() {
                tree_collect_set(c, out);
            }
        }
    }
}

#[derive(Debug)]
enum Void {}

#[derive(Debug)]
struct Impossible<T> {
    _void: Void,
    _marker: PhantomData<T>,
}

trait FallibleSink {
    type Ok;
    type Err;
    fn emit(self, code: i32) -> Result<Self::Ok, Self::Err>;
}

struct RejectSink {
    bias: i32,
}

impl FallibleSink for RejectSink {
    type Ok = Impossible<i32>;
    type Err = i32;

    #[inline(never)]
    fn emit(self, code: i32) -> Result<Self::Ok, Self::Err> {
        Err(code.wrapping_add(self.bias))
    }
}

#[inline(never)]
fn fail_impossible<T>(code: i32) -> Result<Impossible<T>, i32> {
    Err(code)
}

#[inline(never)]
fn fail_void_pair(a: i32, b: u32) -> Result<Void, (i32, u32)> {
    Err((a, b))
}

#[inline(never)]
fn inspect_impossible<T, E, F: FnOnce(E) -> i32>(
    res: Result<Impossible<T>, E>,
    on_err: F,
) -> (bool, bool, i32) {
    let ok = res.is_ok();
    let err = res.is_err();
    let code = match res {
        Ok(imp) => match imp._void {},
        Err(e) => on_err(e),
    };
    (ok, err, code)
}

#[inline(never)]
fn invoke_sink<S: FallibleSink<Err = i32>>(sink: S, code: i32) -> Result<S::Ok, i32> {
    sink.emit(code)
}
`
  const fnDefs = []
  const entryLines = []
  let next = 0
  const name = () => `i${next++}`
  const addSection = (tag, bodyLines) => {
    const fnName = `run_${tag}_${next++}`
    fnDefs.push(`#[inline(never)]\nfn ${fnName}() {\n${bodyLines.join('\n')}\n}\n`)
    entryLines.push(`    ${fnName}();`)
  }

  const tagVariants = [
    ['TagByte::A', 65],
    ['TagByte::B', 66],
    ['TagByte::C', 67],
    ['TagByte::D', 68],
    ['TagByte::X', 0x58],
    ['TagByte::Z', 0x7a],
  ]

  const asciiStrSpecs = [
    { tok: 'tok', sep1: ' + ', sep2: ' :: ', other: 'end' },
    { tok: 'foo', sep1: '::', sep2: ' | ', other: 'bar' },
    { tok: 'ab', sep1: '-cd-', sep2: '-ef-', other: 'gh' },
    { tok: 'mires', sep1: '/', sep2: '//', other: 'js' },
  ]

  const utf8StrSpecs = [
    { tok: 'café', sep1: ' 🦀 ', sep2: ' → ', other: '★' },
    { tok: 'αβ', sep1: '🚀', sep2: '::𝄞::', other: 'ω' },
    { tok: '日本語', sep1: ':🦀:', sep2: ':★:', other: '終' },
    { tok: '🦀é', sep1: ' + ', sep2: ' / ', other: 'π' },
  ]

  const utf8ByteLen = (s) => Buffer.byteLength(s, 'utf8')

  const recipes = [
    // 0: Bit-tagged Box::into_raw provenance across u16, u32, i64, and #[repr(C)] TaggedRec
    () => {
      const lines = []
      const p = name()
      const u16Tag = int(0, 1)
      const u32Tag = int(0, 3)
      const i64Tag = int(0, 7)
      const recTag = int(1, 7)
      lines.push(`    let ${p}_raw16 = Box::into_raw(Box::new(${int(10, 50000)}u16));`)
      lines.push(`    let ${p}_tag16 = black_box(pack_tag(${p}_raw16, ${u16Tag}usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_tag16, 1usize));`)
      lines.push(`    let ${p}_un16: *mut u16 = unpack_ptr(${p}_tag16, 1usize);`)
      lines.push(`    print_bool(ptr::eq(${p}_un16, ${p}_raw16));`)
      lines.push(`    unsafe { *${p}_un16 = (*${p}_un16).wrapping_add(${int(1, 500)}u16); }`)
      lines.push(`    let ${p}_box16 = unsafe { Box::from_raw(${p}_un16) };`)
      lines.push(`    print_u32(*${p}_box16 as u32);`)
      lines.push(`    drop(${p}_box16);`)

      lines.push(`    let ${p}_raw32 = Box::into_raw(Box::new(${int(100, 100000)}u32));`)
      lines.push(`    let ${p}_tag32 = black_box(pack_tag(${p}_raw32, ${u32Tag}usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_tag32, 3usize));`)
      lines.push(`    let ${p}_un32: *mut u32 = unpack_ptr(${p}_tag32, 3usize);`)
      lines.push(`    print_bool(ptr::eq(${p}_un32, ${p}_raw32));`)
      lines.push(`    unsafe { *${p}_un32 = (*${p}_un32).wrapping_mul(3).wrapping_add(${int(1, 99)}u32); }`)
      lines.push(`    let ${p}_box32 = unsafe { Box::from_raw(${p}_un32) };`)
      lines.push(`    print_u32(*${p}_box32);`)
      lines.push(`    drop(${p}_box32);`)

      lines.push(`    let ${p}_raw64 = Box::into_raw(Box::new(${int(-50000, 50000)}i64.wrapping_mul(1000003)));`)
      lines.push(`    let ${p}_tag64 = black_box(pack_tag(${p}_raw64, ${i64Tag}usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_tag64, 7usize));`)
      lines.push(`    let ${p}_un64: *mut i64 = unpack_ptr(${p}_tag64, 7usize);`)
      lines.push(`    print_bool(ptr::eq(${p}_un64, ${p}_raw64));`)
      lines.push(`    unsafe { *${p}_un64 = (*${p}_un64).wrapping_sub(${int(1, 5000)}i64); }`)
      lines.push(`    let ${p}_box64 = unsafe { Box::from_raw(${p}_un64) };`)
      lines.push(`    print_i64(*${p}_box64);`)
      lines.push(`    drop(${p}_box64);`)

      lines.push(`    let ${p}_rawrec = Box::into_raw(Box::new(TaggedRec { id: ${int(1, 999)}u32, weight: ${int(-200, 200)}i32, stamp: ${int(-10000, 10000)}i64 }));`)
      lines.push(`    let ${p}_tagrec = black_box(pack_tag(${p}_rawrec, ${recTag}usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_tagrec, 7usize));`)
      lines.push(`    let ${p}_unrec: *mut TaggedRec = unpack_ptr(${p}_tagrec, 7usize);`)
      lines.push(`    print_bool(ptr::eq(${p}_unrec, ${p}_rawrec));`)
      lines.push(`    unsafe {`)
      lines.push(`        (*${p}_unrec).weight = (*${p}_unrec).weight.wrapping_add(${int(-50, 50)}i32);`)
      lines.push(`        (*${p}_unrec).stamp = (*${p}_unrec).stamp.wrapping_mul(5);`)
      lines.push(`        let erased: *mut () = black_box(${p}_unrec.cast::<()>());`)
      lines.push(`        let id_ptr: *mut u32 = black_box(erased.cast::<u32>());`)
      lines.push(`        *id_ptr = (*id_ptr).wrapping_add(${int(1, 50)}u32);`)
      lines.push(`    }`)
      lines.push(`    let ${p}_boxrec = unsafe { Box::from_raw(${p}_unrec) };`)
      lines.push(`    print_u32(${p}_boxrec.id);`)
      lines.push(`    print_i32(${p}_boxrec.weight);`)
      lines.push(`    print_i64(${p}_boxrec.stamp);`)
      lines.push(`    drop(${p}_boxrec);`)
      addSection('addr_box', lines)
    },

    // 1: Bit-tagged Box<[T]> & Vec::into_raw_parts + slice::from_raw_parts + address offset roundtrips
    () => {
      const lines = []
      const p = name()
      const bsVals = Array.from({ length: int(4, 7) }, () => int(10, 40000))
      const bsK = int(0, bsVals.length - 1)
      lines.push(`    let ${p}_bs: Box<[u16]> = vec![${bsVals.map((v) => `${v}u16`).join(', ')}].into_boxed_slice();`)
      lines.push(`    let ${p}_bs_len = ${p}_bs.len();`)
      lines.push(`    let ${p}_bs_raw = Box::into_raw(${p}_bs) as *mut u16;`)
      lines.push(`    let ${p}_bs_tagged = black_box(pack_tag(${p}_bs_raw, 1usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_bs_tagged, 1usize));`)
      lines.push(`    let ${p}_bs_un: *mut u16 = unpack_ptr(${p}_bs_tagged, 1usize);`)
      lines.push(`    {`)
      lines.push(`        let ro = unsafe { slice::from_raw_parts(${p}_bs_un as *const u16, ${p}_bs_len) };`)
      lines.push(`        let mut acc = 0u32;`)
      lines.push(`        for &x in ro { acc = acc.wrapping_add(x as u32); }`)
      lines.push(`        print_u32(acc);`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let rw = unsafe { slice::from_raw_parts_mut(${p}_bs_un, ${p}_bs_len) };`)
      lines.push(`        rw[${bsK}] = rw[${bsK}].wrapping_add(${int(7, 250)}u16);`)
      lines.push(`    }`)
      lines.push(`    let ${p}_bs_kaddr = black_box((${p}_bs_un as usize) + ${bsK}usize * mem::size_of::<u16>());`)
      lines.push(`    let ${p}_bs_kptr = ${p}_bs_kaddr as *const u16;`)
      lines.push(`    print_usize((${p}_bs_kptr as usize) - (${p}_bs_un as usize));`)
      lines.push(`    print_i32(unsafe { ${p}_bs_kptr.offset_from(${p}_bs_un) } as i32);`)
      lines.push(`    print_bool(ptr::eq(${p}_bs_kptr, unsafe { ${p}_bs_un.add(${bsK}) }));`)
      lines.push(`    print_u32(unsafe { *${p}_bs_kptr } as u32);`)
      lines.push(`    let ${p}_bs_back: Box<[u16]> = unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(${p}_bs_un, ${p}_bs_len)) };`)
      lines.push(`    print_u32(${p}_bs_back[${bsK}] as u32);`)
      lines.push(`    drop(${p}_bs_back);`)

      const v32Vals = Array.from({ length: int(4, 7) }, () => int(1, 50000))
      const v32K = int(0, v32Vals.length - 1)
      const v32Tag = int(1, 3)
      lines.push(`    let ${p}_v32: Vec<u32> = vec![${v32Vals.map((v) => `${v}u32`).join(', ')}];`)
      lines.push(`    let (${p}_v32_ptr, ${p}_v32_len, ${p}_v32_cap) = ${p}_v32.into_raw_parts();`)
      lines.push(`    let ${p}_v32_tag = black_box(pack_tag(${p}_v32_ptr, ${v32Tag}usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_v32_tag, 3usize));`)
      lines.push(`    let ${p}_v32_un: *mut u32 = unpack_ptr(${p}_v32_tag, 3usize);`)
      lines.push(`    let ${p}_v32_kptr = black_box((${p}_v32_un as usize) + ${v32K}usize * mem::size_of::<u32>()) as *mut u32;`)
      lines.push(`    print_usize((${p}_v32_kptr as usize) - (${p}_v32_un as usize));`)
      lines.push(`    print_i32(unsafe { ${p}_v32_kptr.offset_from(${p}_v32_un) } as i32);`)
      lines.push(`    unsafe { *${p}_v32_kptr = (*${p}_v32_kptr).wrapping_add(${int(11, 999)}u32); }`)
      lines.push(`    {`)
      lines.push(`        let s = unsafe { slice::from_raw_parts(${p}_v32_un as *const u32, ${p}_v32_len) };`)
      lines.push(`        print_u32(s[${v32K}]);`)
      lines.push(`    }`)
      lines.push(`    let ${p}_v32_back = unsafe { Vec::from_raw_parts(${p}_v32_un, ${p}_v32_len, ${p}_v32_cap) };`)
      lines.push(`    print_u32(${p}_v32_back.iter().copied().fold(0u32, |a, b| a.wrapping_add(b)));`)
      lines.push(`    drop(${p}_v32_back);`)

      const epCount = int(3, 6)
      const epK = int(0, epCount - 1)
      const epTag = int(1, 3)
      lines.push(`    let ${p}_vep: Vec<ElemPair> = vec![`)
      for (let i = 0; i < epCount; i += 1) {
        lines.push(`        ElemPair { key: ${int(1, 9000)}u32, val: ${int(-500, 500)}i32 },`)
      }
      lines.push(`    ];`)
      lines.push(`    let (${p}_ep_ptr, ${p}_ep_len, ${p}_ep_cap) = ${p}_vep.into_raw_parts();`)
      lines.push(`    let ${p}_ep_tag = black_box(pack_tag(${p}_ep_ptr, ${epTag}usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_ep_tag, 3usize));`)
      lines.push(`    let ${p}_ep_un: *mut ElemPair = unpack_ptr(${p}_ep_tag, 3usize);`)
      lines.push(`    let ${p}_ep_kptr = black_box((${p}_ep_un as usize) + ${epK}usize * mem::size_of::<ElemPair>()) as *mut ElemPair;`)
      lines.push(`    print_usize((${p}_ep_kptr as usize) - (${p}_ep_un as usize));`)
      lines.push(`    print_bool(ptr::eq(${p}_ep_kptr, unsafe { ${p}_ep_un.add(${epK}) }));`)
      lines.push(`    unsafe {`)
      lines.push(`        (*${p}_ep_kptr).key = (*${p}_ep_kptr).key.wrapping_add(${int(5, 75)}u32);`)
      lines.push(`        (*${p}_ep_kptr).val = (*${p}_ep_kptr).val.wrapping_sub(${int(5, 75)}i32);`)
      lines.push(`    }`)
      lines.push(`    let ${p}_ep_back = unsafe { Vec::from_raw_parts(${p}_ep_un, ${p}_ep_len, ${p}_ep_cap) };`)
      lines.push(`    print_u32(${p}_ep_back[${epK}].key);`)
      lines.push(`    print_i32(${p}_ep_back[${epK}].val);`)
      lines.push(`    drop(${p}_ep_back);`)
      addSection('addr_slices', lines)
    },

    // 2: Multiple simultaneous live heap allocations non-overlap + >4 KiB buffer interior offset
    () => {
      const lines = []
      const p = name()
      const m64Vals = Array.from({ length: int(3, 5) }, () => int(-2000, 2000))
      const m64K = int(0, m64Vals.length - 1)
      lines.push(`    let ${p}_m0_raw = Box::into_raw(Box::new(${int(10, 9999)}u32));`)
      lines.push(`    let (${p}_m1_raw, ${p}_m1_len, ${p}_m1_cap) = vec![${int(1, 900)}u16, ${int(1, 900)}u16, ${int(1, 900)}u16, ${int(1, 900)}u16].into_raw_parts();`)
      lines.push(`    let (${p}_m2_raw, ${p}_m2_len, ${p}_m2_cap) = vec![${m64Vals.map((v) => `${v}i64`).join(', ')}].into_raw_parts();`)
      lines.push(`    let ${p}_m3_box: Box<[ElemPair]> = vec![ElemPair { key: ${int(1, 99)}u32, val: ${int(-99, 99)}i32 }, ElemPair { key: ${int(1, 99)}u32, val: ${int(-99, 99)}i32 }].into_boxed_slice();`)
      lines.push(`    let ${p}_m3_len = ${p}_m3_box.len();`)
      lines.push(`    let ${p}_m3_raw = Box::into_raw(${p}_m3_box) as *mut ElemPair;`)
      lines.push(`    let ${p}_tags = [`)
      lines.push(`        black_box(pack_tag(${p}_m0_raw, 2usize)),`)
      lines.push(`        black_box(pack_tag(${p}_m1_raw, 1usize)),`)
      lines.push(`        black_box(pack_tag(${p}_m2_raw, 5usize)),`)
      lines.push(`        black_box(pack_tag(${p}_m3_raw, 3usize)),`)
      lines.push(`    ];`)
      lines.push(`    print_usize(unpack_tag(${p}_tags[0], 3usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_tags[1], 1usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_tags[2], 7usize));`)
      lines.push(`    print_usize(unpack_tag(${p}_tags[3], 3usize));`)
      lines.push(`    let ${p}_u0: *mut u32 = unpack_ptr(${p}_tags[0], 3usize);`)
      lines.push(`    let ${p}_u1: *mut u16 = unpack_ptr(${p}_tags[1], 1usize);`)
      lines.push(`    let ${p}_u2: *mut i64 = unpack_ptr(${p}_tags[2], 7usize);`)
      lines.push(`    let ${p}_u3: *mut ElemPair = unpack_ptr(${p}_tags[3], 3usize);`)
      lines.push(`    let ${p}_bases = [${p}_u0 as usize, ${p}_u1 as usize, ${p}_u2 as usize, ${p}_u3 as usize];`)
      lines.push(`    let ${p}_sizes = [mem::size_of::<u32>(), ${p}_m1_len * mem::size_of::<u16>(), ${p}_m2_len * mem::size_of::<i64>(), ${p}_m3_len * mem::size_of::<ElemPair>()];`)
      lines.push(`    for a in 0..4usize {`)
      lines.push(`        for b in (a + 1)..4usize {`)
      lines.push(`            print_bool(ranges_disjoint(${p}_bases[a], ${p}_sizes[a], ${p}_bases[b], ${p}_sizes[b]));`)
      lines.push(`            print_bool(!ptr::eq(${p}_bases[a] as *const (), ${p}_bases[b] as *const ()));`)
      lines.push(`        }`)
      lines.push(`    }`)
      lines.push(`    let ${p}_m2_kptr = black_box((${p}_u2 as usize) + ${m64K}usize * mem::size_of::<i64>()) as *mut i64;`)
      lines.push(`    unsafe {`)
      lines.push(`        *${p}_u0 = (*${p}_u0).wrapping_add(17);`)
      lines.push(`        *${p}_u1.add(2) = (*${p}_u1.add(2)).wrapping_add(23);`)
      lines.push(`        *${p}_m2_kptr = (*${p}_m2_kptr).wrapping_add(1001i64);`)
      lines.push(`        (*${p}_u3.add(1)).val = (*${p}_u3.add(1)).val.wrapping_add(31);`)
      lines.push(`    }`)
      lines.push(`    let ${p}_r0 = unsafe { Box::from_raw(${p}_u0) };`)
      lines.push(`    let ${p}_r1 = unsafe { Vec::from_raw_parts(${p}_u1, ${p}_m1_len, ${p}_m1_cap) };`)
      lines.push(`    let ${p}_r2 = unsafe { Vec::from_raw_parts(${p}_u2, ${p}_m2_len, ${p}_m2_cap) };`)
      lines.push(`    let ${p}_r3 = unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(${p}_u3, ${p}_m3_len)) };`)
      lines.push(`    print_u32(*${p}_r0);`)
      lines.push(`    print_u32(${p}_r1[2] as u32);`)
      lines.push(`    print_i64(${p}_r2[${m64K}]);`)
      lines.push(`    print_i32(${p}_r3[1].val);`)
      lines.push(`    drop(${p}_r0);`)
      lines.push(`    drop(${p}_r1);`)
      lines.push(`    drop(${p}_r2);`)
      lines.push(`    drop(${p}_r3);`)

      const bigLen = int(4300, 5000)
      const bigK = int(4100, bigLen - 1)
      const bigVal = int(1, 250)
      lines.push(`    let mut ${p}_big = vec![0u8; ${bigLen}usize];`)
      lines.push(`    ${p}_big[${bigK}] = ${bigVal}u8;`)
      lines.push(`    let ${p}_big_ptr = black_box((${p}_big.as_ptr() as usize) + ${bigK}usize) as *const u8;`)
      lines.push(`    print_usize((${p}_big_ptr as usize) - (${p}_big.as_ptr() as usize));`)
      lines.push(`    print_bool(ptr::eq(${p}_big_ptr, unsafe { ${p}_big.as_ptr().add(${bigK}) }));`)
      lines.push(`    print_u32(unsafe { *${p}_big_ptr } as u32);`)
      lines.push(`    drop(${p}_big);`)
      addSection('addr_multi', lines)
    },

    // 3: Flat POD `slice::as_chunks` / `as_chunks_mut` across u8, u16, u32, i32 (N in {2, 3, 4})
    () => {
      const lines = []
      const c = name()
      const widths = [2, 3, 4]
      for (let i = widths.length - 1; i > 0; i -= 1) {
        const j = int(0, i)
        const tmp = widths[i]
        widths[i] = widths[j]
        widths[j] = tmp
      }
      const nU8 = widths[0]
      const nU16 = widths[1]
      const nU32 = widths[2]
      const nI32 = pick([2, 3, 4])

      const bVals = Array.from({ length: int(7, 13) }, () => int(0, 255))
      const bSubStart = int(1, 3)
      lines.push(`    let mut ${c}_u8 = black_box([${bVals.map((v) => `${v}u8`).join(', ')}]);`)
      lines.push(`    {`)
      lines.push(`        let (chunks, rem) = ${c}_u8.as_chunks::<${nU8}>();`)
      lines.push(`        print_usize(chunks.len());`)
      lines.push(`        print_usize(rem.len());`)
      lines.push(`        print_bool(ptr::eq(chunks.as_ptr().cast::<u8>(), ${c}_u8.as_ptr()));`)
      lines.push(`        print_bool(chunks.as_flattened() == &${c}_u8[..chunks.len() * ${nU8}]);`)
      lines.push(`        let mut acc = 0u32;`)
      lines.push(`        for ch in chunks {`)
      lines.push(`            for &b in ch { acc = acc.wrapping_mul(31).wrapping_add(b as u32); }`)
      lines.push(`        }`)
      lines.push(`        for &b in rem { acc = acc.wrapping_mul(17).wrapping_add(b as u32); }`)
      lines.push(`        print_u32(acc);`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let (chunks_m, rem_m) = ${c}_u8[${bSubStart}..].as_chunks_mut::<${nU8}>();`)
      lines.push(`        for (ci, ch) in chunks_m.iter_mut().enumerate() {`)
      lines.push(`            for (ei, b) in ch.iter_mut().enumerate() {`)
      lines.push(`                *b = b.wrapping_add(((ci * ${nU8} + ei) as u8) ^ ${int(1, 127)}u8);`)
      lines.push(`            }`)
      lines.push(`        }`)
      lines.push(`        if let Some(first_ch) = chunks_m.first_mut() {`)
      lines.push(`            *first_ch = [${Array.from({ length: nU8 }, () => `${int(1, 250)}u8`).join(', ')}];`)
      lines.push(`        }`)
      lines.push(`        for b in rem_m.iter_mut() { *b = b.wrapping_add(7); }`)
      lines.push(`    }`)
      lines.push(`    print_u32(${c}_u8.iter().enumerate().fold(0u32, |a, (i, &b)| a.wrapping_mul(13).wrapping_add((b as u32) ^ (i as u32))));`)

      const u16Vals = Array.from({ length: int(6, 11) }, () => int(0, 60000))
      lines.push(`    let mut ${c}_u16: Vec<u16> = black_box(vec![${u16Vals.map((v) => `${v}u16`).join(', ')}]);`)
      lines.push(`    {`)
      lines.push(`        let (chunks, rem) = ${c}_u16.as_chunks::<${nU16}>();`)
      lines.push(`        print_usize(chunks.len());`)
      lines.push(`        print_usize(rem.len());`)
      lines.push(`        print_bool(chunks.as_flattened() == &${c}_u16[..chunks.len() * ${nU16}]);`)
      lines.push(`        let mut acc = 0u32;`)
      lines.push(`        for ch in chunks { for &v in ch { acc = acc.wrapping_add(v as u32); } }`)
      lines.push(`        for &v in rem { acc = acc.wrapping_sub(v as u32); }`)
      lines.push(`        print_u32(acc);`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let (chunks_m, rem_m) = ${c}_u16.as_chunks_mut::<${nU16}>();`)
      lines.push(`        for ch in chunks_m.iter_mut() { ch[0] = ch[0].wrapping_add(${int(10, 500)}u16); }`)
      lines.push(`        for r in rem_m.iter_mut() { *r = r.wrapping_add(19u16); }`)
      lines.push(`    }`)
      lines.push(`    print_u32(${c}_u16.iter().copied().fold(0u32, |a, v| a.wrapping_mul(17).wrapping_add(v as u32)));`)

      const u32Vals = Array.from({ length: int(5, 10) }, () => int(0, 100000))
      lines.push(`    let mut ${c}_u32 = black_box([${u32Vals.map((v) => `${v}u32`).join(', ')}]);`)
      lines.push(`    {`)
      lines.push(`        let (chunks, rem) = ${c}_u32.as_chunks::<${nU32}>();`)
      lines.push(`        print_usize(chunks.len());`)
      lines.push(`        print_usize(rem.len());`)
      lines.push(`        print_bool(ptr::eq(chunks.as_ptr().cast::<u32>(), ${c}_u32.as_ptr()));`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let (chunks_m, rem_m) = ${c}_u32.as_chunks_mut::<${nU32}>();`)
      lines.push(`        for (i, ch) in chunks_m.iter_mut().enumerate() {`)
      lines.push(`            ch[${nU32 - 1}] = ch[${nU32 - 1}].wrapping_add(((i as u32) + 1).wrapping_mul(101));`)
      lines.push(`        }`)
      lines.push(`        if let Some(last) = rem_m.last_mut() { *last = last.wrapping_add(37); }`)
      lines.push(`    }`)
      lines.push(`    print_u32(${c}_u32.iter().copied().fold(0u32, |a, v| a.wrapping_mul(7).wrapping_add(v)));`)

      const i32Vals = Array.from({ length: int(5, 10) }, () => int(-2000, 2000))
      lines.push(`    let mut ${c}_i32: Vec<i32> = black_box(vec![${i32Vals.map((v) => `${v}i32`).join(', ')}]);`)
      lines.push(`    {`)
      lines.push(`        let (chunks_m, rem_m) = ${c}_i32.as_chunks_mut::<${nI32}>();`)
      lines.push(`        print_usize(chunks_m.len());`)
      lines.push(`        print_usize(rem_m.len());`)
      lines.push(`        for ch in chunks_m.iter_mut() {`)
      lines.push(`            ch[0] = ch[0].wrapping_sub(${int(-50, 50)}i32);`)
      lines.push(`            ch[1] = ch[1].wrapping_add(${int(-50, 50)}i32);`)
      lines.push(`        }`)
      lines.push(`        for r in rem_m.iter_mut() { *r = r.wrapping_neg(); }`)
      lines.push(`    }`)
      lines.push(`    print_i32(${c}_i32.iter().copied().fold(0i32, |a, v| a.wrapping_mul(11).wrapping_add(v)));`)
      lines.push(`    let ${c}_short = black_box([${int(1, 90)}u16, ${int(1, 90)}u16]);`)
      lines.push(`    let (${c}_sc, ${c}_sr) = ${c}_short.as_chunks::<3>();`)
      lines.push(`    print_usize(${c}_sc.len());`)
      lines.push(`    print_usize(${c}_sr.len());`)
      addSection('chunks_flat', lines)
    },

    // 4: Nested POD chunks (`as_chunks::<2>` on `&[[u8; 2]]`, `as_chunks_mut::<2>` on `&mut [[u16; 2]]`, 4->2)
    () => {
      const lines = []
      const c = name()
      const nb8 = Array.from({ length: int(10, 15) }, () => int(1, 250))
      lines.push(`    let ${c}_nb8: Vec<u8> = black_box(vec![${nb8.map((v) => `${v}u8`).join(', ')}]);`)
      lines.push(`    let (${c}_c2, ${c}_r2) = ${c}_nb8.as_chunks::<2>();`)
      lines.push(`    let (${c}_c2x2, ${c}_r2x2) = ${c}_c2.as_chunks::<2>();`)
      lines.push(`    print_usize(${c}_c2x2.len());`)
      lines.push(`    print_usize(${c}_r2x2.len());`)
      lines.push(`    print_usize(${c}_r2.len());`)
      lines.push(`    let mut ${c}_n8acc = 0u32;`)
      lines.push(`    for blk in ${c}_c2x2 {`)
      lines.push(`        for pair in blk {`)
      lines.push(`            ${c}_n8acc = ${c}_n8acc.wrapping_mul(29).wrapping_add((pair[0] as u32) + ((pair[1] as u32) << 8));`)
      lines.push(`        }`)
      lines.push(`    }`)
      lines.push(`    for pair in ${c}_r2x2 { ${c}_n8acc = ${c}_n8acc.wrapping_add((pair[0] as u32) + (pair[1] as u32)); }`)
      lines.push(`    print_u32(${c}_n8acc);`)

      const nb16 = Array.from({ length: int(9, 14) }, () => int(10, 30000))
      lines.push(`    let mut ${c}_nb16: Vec<u16> = black_box(vec![${nb16.map((v) => `${v}u16`).join(', ')}]);`)
      lines.push(`    {`)
      lines.push(`        let (m2, rm2) = ${c}_nb16.as_chunks_mut::<2>();`)
      lines.push(`        let (m2x2, rm2x2) = m2.as_chunks_mut::<2>();`)
      lines.push(`        print_usize(m2x2.len());`)
      lines.push(`        print_usize(rm2x2.len());`)
      lines.push(`        for (i, blk) in m2x2.iter_mut().enumerate() {`)
      lines.push(`            blk[0][1] = blk[0][1].wrapping_add((i as u16) + 5);`)
      lines.push(`            blk[1][0] = blk[1][0].wrapping_add(13);`)
      lines.push(`        }`)
      lines.push(`        if let Some(tail_pair) = rm2x2.first_mut() { tail_pair[0] = tail_pair[0].wrapping_add(21); }`)
      lines.push(`        if let Some(odd) = rm2.first_mut() { *odd = odd.wrapping_add(3); }`)
      lines.push(`    }`)
      lines.push(`    print_u32(${c}_nb16.iter().copied().fold(0u32, |a, v| a.wrapping_mul(19).wrapping_add(v as u32)));`)

      const nb4 = Array.from({ length: int(16, 20) }, () => int(1, 200))
      lines.push(`    let mut ${c}_nb4: Vec<u8> = black_box(vec![${nb4.map((v) => `${v}u8`).join(', ')}]);`)
      lines.push(`    {`)
      lines.push(`        let (c4, _) = ${c}_nb4.as_chunks_mut::<4>();`)
      lines.push(`        let (c2x4, rem2x4) = c4.as_chunks_mut::<2>();`)
      lines.push(`        print_usize(c2x4.len());`)
      lines.push(`        print_usize(rem2x4.len());`)
      lines.push(`        for grp in c2x4.iter_mut() {`)
      lines.push(`            grp[0][0] = grp[0][0].wrapping_add(1);`)
      lines.push(`            grp[1][3] = grp[1][3].wrapping_add(2);`)
      lines.push(`        }`)
      lines.push(`    }`)
      lines.push(`    print_u32(${c}_nb4.iter().copied().fold(0u32, |a, b| a.wrapping_mul(23).wrapping_add(b as u32)));`)
      addSection('chunks_nested', lines)
    },

    // 5: Homogeneous POD wrappers (`PodElemDag` / `PodQuad` / `PodPair` / recursive `Arr2`/`Arr4`)
    () => {
      const lines = []
      const d = name()
      const qCount = int(2, 4)
      lines.push(`    let mut ${d}_quads: Vec<PodQuad> = black_box(vec![`)
      for (let i = 0; i < qCount; i += 1) {
        lines.push(`        PodQuad([${int(-200, 200)}i32, ${int(-200, 200)}i32, ${int(-200, 200)}i32, ${int(-200, 200)}i32]),`)
      }
      lines.push(`    ]);`)
      lines.push(`    {`)
      lines.push(`        let (pre, mid, suf) = unsafe { ${d}_quads.align_to::<i32>() };`)
      lines.push(`        print_bool(pre.is_empty() && suf.is_empty());`)
      lines.push(`        print_usize(mid.len());`)
      lines.push(`        print_i32(mid.iter().copied().fold(0i32, |a, v| a.wrapping_add(v)));`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let (pre, mid, suf) = unsafe { ${d}_quads.align_to_mut::<i32>() };`)
      lines.push(`        print_bool(pre.is_empty() && suf.is_empty());`)
      lines.push(`        for (idx, slot) in mid.iter_mut().enumerate() { *slot = slot.wrapping_add((idx as i32) * 3); }`)
      lines.push(`    }`)
      lines.push(`    print_i32(${d}_quads[0].0[2].wrapping_add(${d}_quads[${qCount - 1}].0[3]));`)

      const flat8 = Array.from({ length: 8 }, () => int(-500, 500))
      lines.push(`    let ${d}_flat8 = black_box([${flat8.map((v) => `${v}i32`).join(', ')}]);`)
      lines.push(`    let (${d}_qp, ${d}_qm, ${d}_qs) = unsafe { ${d}_flat8.align_to::<PodQuad>() };`)
      lines.push(`    print_bool(${d}_qp.is_empty() && ${d}_qs.is_empty());`)
      lines.push(`    print_usize(${d}_qm.len());`)
      lines.push(`    print_i32(${d}_qm[0].0[1].wrapping_add(${d}_qm[1].0[2]));`)
      lines.push(`    let (${d}_ap, ${d}_am, ${d}_as) = unsafe { ${d}_flat8.align_to::<Arr4<i32>>() };`)
      lines.push(`    print_bool(${d}_ap.is_empty() && ${d}_as.is_empty());`)
      lines.push(`    print_i32(${d}_am[0].0.0.wrapping_add(${d}_am[0].1.1).wrapping_add(${d}_am[1].0.1).wrapping_add(${d}_am[1].1.0));`)

      const u32Words = Array.from({ length: int(3, 6) }, () => (int(0, 65535) << 16) | int(0, 65535))
      lines.push(`    let ${d}_words: Vec<u32> = black_box(vec![${u32Words.map((v) => `${v >>> 0}u32`).join(', ')}]);`)
      lines.push(`    let (${d}_pp, ${d}_pm, ${d}_ps) = unsafe { ${d}_words.align_to::<PodPair>() };`)
      lines.push(`    print_bool(${d}_pp.is_empty() && ${d}_ps.is_empty());`)
      lines.push(`    print_usize(${d}_pm.len());`)
      lines.push(`    for (idx, pair) in ${d}_pm.iter().enumerate() {`)
      lines.push(`        let w = ${d}_words[idx];`)
      lines.push(`        print_bool(pair.0 == (w & 0xffff) as u16 && pair.1 == (w >> 16) as u16);`)
      lines.push(`    }`)

      lines.push(`    let mut ${d}_arr4 = black_box(Arr4(Arr2(${int(-100, 100)}i32, ${int(-100, 100)}i32), Arr2(${int(-100, 100)}i32, ${int(-100, 100)}i32)));`)
      lines.push(`    {`)
      lines.push(`        let ro = unsafe { slice::from_raw_parts((&${d}_arr4 as *const Arr4<i32>).cast::<i32>(), 4) };`)
      lines.push(`        print_i32(ro[0].wrapping_add(ro[1]).wrapping_add(ro[2]).wrapping_add(ro[3]));`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let rw = unsafe { slice::from_raw_parts_mut((&mut ${d}_arr4 as *mut Arr4<i32>).cast::<i32>(), 4) };`)
      lines.push(`        rw[1] = rw[1].wrapping_add(40);`)
      lines.push(`        rw[3] = rw[3].wrapping_sub(15);`)
      lines.push(`    }`)
      lines.push(`    print_i32(${d}_arr4.0.1);`)
      lines.push(`    print_i32(${d}_arr4.1.1);`)

      lines.push(`    let mut ${d}_arr4_u16 = black_box(Arr4(Arr2(${int(1, 9000)}u16, ${int(1, 9000)}u16), Arr2(${int(1, 9000)}u16, ${int(1, 9000)}u16)));`)
      lines.push(`    {`)
      lines.push(`        let rw = unsafe { slice::from_raw_parts_mut((&mut ${d}_arr4_u16 as *mut Arr4<u16>).cast::<u16>(), 4) };`)
      lines.push(`        rw.rotate_left(1);`)
      lines.push(`    }`)
      lines.push(`    print_u32((${d}_arr4_u16.0.0 as u32) + (${d}_arr4_u16.1.1 as u32));`)

      lines.push(`    let mut ${d}_mu64: MaybeUninit<Arr4<u64>> = MaybeUninit::uninit();`)
      lines.push(`    unsafe {`)
      lines.push(`        let dst = slice::from_raw_parts_mut(${d}_mu64.as_mut_ptr().cast::<u64>(), 4);`)
      lines.push(`        dst[0] = ${int(1, 50000)}u64;`)
      lines.push(`        dst[1] = 9007199254740993u64;`)
      lines.push(`        dst[2] = ${int(1, 50000)}u64;`)
      lines.push(`        dst[3] = ${int(1, 50000)}u64.wrapping_mul(1000003);`)
      lines.push(`    }`)
      lines.push(`    let ${d}_init64 = unsafe { ${d}_mu64.assume_init() };`)
      lines.push(`    print_u64(${d}_init64.0.0.wrapping_add(${d}_init64.0.1).wrapping_add(${d}_init64.1.0).wrapping_add(${d}_init64.1.1));`)
      addSection('pod_wrappers', lines)
    },

    // 6: Guaranteed-aligned `AlignedBytes16` `align_to`, alignment-invariant `align_to`, & 1-byte `#[repr(u8)]` enum views
    () => {
      const lines = []
      const d = name()
      const ab16 = Array.from({ length: 16 }, () => int(0, 255))
      lines.push(`    let mut ${d}_ab = black_box(AlignedBytes16([${ab16.map((v) => `${v}u8`).join(', ')}]));`)
      lines.push(`    {`)
      lines.push(`        let (p32, m32, s32) = unsafe { ${d}_ab.0.align_to::<u32>() };`)
      lines.push(`        print_bool(p32.is_empty() && s32.is_empty());`)
      lines.push(`        print_usize(m32.len());`)
      lines.push(`        print_u32(m32[0] ^ m32[3]);`)
      lines.push(`        let (p64, m64, s64) = unsafe { ${d}_ab.0.align_to::<u64>() };`)
      lines.push(`        print_bool(p64.is_empty() && s64.is_empty());`)
      lines.push(`        print_usize(m64.len());`)
      lines.push(`        print_u64(m64[0] ^ m64[1]);`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let (pm, mm, sm) = unsafe { ${d}_ab.0.align_to_mut::<u32>() };`)
      lines.push(`        print_bool(pm.is_empty() && sm.is_empty());`)
      lines.push(`        mm[1] = mm[1].wrapping_add(0x0102_0304u32);`)
      lines.push(`    }`)
      lines.push(`    print_u32(${d}_ab.0.iter().enumerate().fold(0u32, |a, (i, &b)| a.wrapping_mul(31).wrapping_add((b as u32) + (i as u32))));`)

      const unal13 = Array.from({ length: 13 }, () => int(0, 255))
      lines.push(`    let ${d}_u13 = black_box([${unal13.map((v) => `${v}u8`).join(', ')}]);`)
      lines.push(`    let (${d}_up, ${d}_um, ${d}_us) = unsafe { ${d}_u13.align_to::<u32>() };`)
      lines.push(`    print_bool(${d}_up.len() + ${d}_um.len() * 4 + ${d}_us.len() == ${d}_u13.len());`)
      lines.push(`    print_bool(ptr::eq(unsafe { ${d}_u13.as_ptr().add(${d}_up.len()) }.cast::<()>(), ${d}_um.as_ptr().cast::<()>()));`)
      lines.push(`    let mut ${d}_recon = Vec::with_capacity(13);`)
      lines.push(`    ${d}_recon.extend_from_slice(${d}_up);`)
      lines.push(`    for &w in ${d}_um { ${d}_recon.extend_from_slice(&w.to_ne_bytes()); }`)
      lines.push(`    ${d}_recon.extend_from_slice(${d}_us);`)
      lines.push(`    print_bool(${d}_recon.as_slice() == ${d}_u13.as_slice());`)

      const tcPick = Array.from({ length: 4 }, () => pick(tagVariants))
      const tfPick = Array.from({ length: 5 }, () => pick(tagVariants))
      const tfMut0 = pick(tagVariants)
      const tfMut4 = pick(tagVariants)
      const tsPick = Array.from({ length: 6 }, () => pick(tagVariants))
      lines.push(`    let ${d}_tc = black_box(TinyCode([${tcPick.map(([v]) => v).join(', ')}]));`)
      lines.push(`    let ${d}_tc_bytes = unsafe { slice::from_raw_parts((&${d}_tc as *const TinyCode).cast::<u8>(), 4) };`)
      lines.push(`    print_bool(${d}_tc_bytes == &[${tcPick.map(([, b]) => `${b}u8`).join(', ')}]);`)
      lines.push(`    let ${d}_tc_arr: &[u8; 4] = unsafe { &*(&${d}_tc as *const TinyCode as *const [u8; 4]) };`)
      lines.push(`    print_u32((${d}_tc_arr[0] as u32) + (${d}_tc_arr[1] as u32) + (${d}_tc_arr[2] as u32) + (${d}_tc_arr[3] as u32));`)

      lines.push(`    let mut ${d}_tf = black_box(TagFrame {`)
      lines.push(`        head: ${tfPick[0][0]},`)
      lines.push(`        body: [${tfPick[1][0]}, ${tfPick[2][0]}, ${tfPick[3][0]}],`)
      lines.push(`        tail: ${tfPick[4][0]},`)
      lines.push(`    });`)
      lines.push(`    {`)
      lines.push(`        let ro = unsafe { slice::from_raw_parts((&${d}_tf as *const TagFrame).cast::<u8>(), mem::size_of::<TagFrame>()) };`)
      lines.push(`        print_usize(ro.len());`)
      lines.push(`        print_bool(ro == &[${tfPick.map(([, b]) => `${b}u8`).join(', ')}]);`)
      lines.push(`    }`)
      lines.push(`    {`)
      lines.push(`        let rw = unsafe { slice::from_raw_parts_mut((&mut ${d}_tf as *mut TagFrame).cast::<u8>(), mem::size_of::<TagFrame>()) };`)
      lines.push(`        rw[0] = ${tfMut0[1]}u8;`)
      lines.push(`        rw[4] = ${tfMut4[1]}u8;`)
      lines.push(`    }`)
      lines.push(`    print_u32(tag_byte_score(${d}_tf.head) + tag_byte_score(${d}_tf.body[1]) + tag_byte_score(${d}_tf.tail));`)

      lines.push(`    let ${d}_ts = black_box([${tsPick.map(([v]) => v).join(', ')}]);`)
      lines.push(`    let (${d}_ep, ${d}_em, ${d}_es) = unsafe { ${d}_ts.align_to::<u8>() };`)
      lines.push(`    print_bool(${d}_ep.is_empty() && ${d}_es.is_empty());`)
      lines.push(`    print_bool(${d}_em == &[${tsPick.map(([, b]) => `${b}u8`).join(', ')}]);`)
      addSection('pod_enum_align', lines)
    },

    // 7: Selective fat-slice `&str` pointer/offset provenance (literals, heap String, encode_utf8, from_str)
    () => {
      const lines = []
      const s = name()
      const asc = pick(asciiStrSpecs)
      const ascBase = `${asc.tok}${asc.sep1}${asc.tok}${asc.sep2}${asc.tok}:${asc.other}`
      const ascLen = utf8ByteLen(asc.tok)
      const ascOff1 = ascLen + utf8ByteLen(asc.sep1)
      const ascOff2 = ascOff1 + ascLen + utf8ByteLen(asc.sep2)

      const utf = pick(utf8StrSpecs)
      const utfBase = `${utf.tok}${utf.sep1}${utf.tok}${utf.sep2}${utf.tok}|${utf.other}`
      const utfLen = utf8ByteLen(utf.tok)
      const utfOff1 = utfLen + utf8ByteLen(utf.sep1)
      const utfOff2 = utfOff1 + utfLen + utf8ByteLen(utf.sep2)

      lines.push(`    let ${s}_asc: &str = black_box("${ascBase}");`)
      lines.push(`    let ${s}_a1 = black_box(&${s}_asc[0..${ascLen}]);`)
      lines.push(`    let ${s}_a1_dup = black_box(&${s}_asc[0..${ascLen}]);`)
      lines.push(`    let ${s}_a2 = black_box(&${s}_asc[${ascOff1}..${ascOff1 + ascLen}]);`)
      lines.push(`    let ${s}_a3 = black_box(&${s}_asc[${ascOff2}..${ascOff2 + ascLen}]);`)
      lines.push(`    let ${s}_a_end = black_box(&${s}_asc[${s}_asc.len()..]);`)
      lines.push(`    print_bool(${s}_a1 == ${s}_a2 && ${s}_a2 == ${s}_a3);`)
      lines.push(`    print_bool(ptr::eq(${s}_a1, ${s}_a1_dup));`)
      lines.push(`    print_bool(!ptr::eq(${s}_a1, ${s}_a2));`)
      lines.push(`    print_bool(!ptr::eq(${s}_a2, ${s}_a3));`)
      lines.push(`    print_bool(ptr::eq(${s}_a1.as_ptr(), ${s}_a1_dup.as_ptr()));`)
      lines.push(`    print_bool(!ptr::eq(${s}_a1.as_ptr(), ${s}_a2.as_ptr()));`)
      lines.push(`    print_usize((${s}_a2.as_ptr() as usize) - (${s}_asc.as_ptr() as usize));`)
      lines.push(`    print_usize(str_sub_offset(${s}_asc, ${s}_a3));`)
      lines.push(`    print_i32(str_sub_offset_from(${s}_asc, ${s}_a2));`)
      lines.push(`    print_i32(unsafe { ${s}_a3.as_ptr().offset_from(${s}_asc.as_ptr()) } as i32);`)
      lines.push(`    print_usize(str_sub_offset(${s}_asc, ${s}_a_end));`)
      lines.push(`    print_bool(str_sub_offset(${s}_asc, ${s}_a_end) == ${s}_asc.len());`)
      lines.push(`    print_str(${s}_asc);`)
      lines.push(`    print_str(${s}_a2);`)

      lines.push(`    let ${s}_utf: &str = black_box("${utfBase}");`)
      lines.push(`    let ${s}_u1 = black_box(&${s}_utf[0..${utfLen}]);`)
      lines.push(`    let ${s}_u1_dup = black_box(&${s}_utf[0..${utfLen}]);`)
      lines.push(`    let ${s}_u2 = black_box(&${s}_utf[${utfOff1}..${utfOff1 + utfLen}]);`)
      lines.push(`    let ${s}_u3 = black_box(&${s}_utf[${utfOff2}..${utfOff2 + utfLen}]);`)
      lines.push(`    let ${s}_u_end = black_box(&${s}_utf[${s}_utf.len()..]);`)
      lines.push(`    print_bool(${s}_u1 == ${s}_u2 && ${s}_u2 == ${s}_u3);`)
      lines.push(`    print_bool(ptr::eq(${s}_u1, ${s}_u1_dup));`)
      lines.push(`    print_bool(!ptr::eq(${s}_u1, ${s}_u2));`)
      lines.push(`    print_bool(!ptr::eq(${s}_u1, ${s}_u3));`)
      lines.push(`    print_usize(str_sub_offset(${s}_utf, ${s}_u2));`)
      lines.push(`    print_usize(str_sub_offset(${s}_utf, ${s}_u3));`)
      lines.push(`    print_i32(str_sub_offset_from(${s}_utf, ${s}_u_end));`)
      lines.push(`    print_str(${s}_utf);`)
      lines.push(`    print_str(${s}_u3);`)

      lines.push(`    let ${s}_owned = black_box(String::from("${utfBase}"));`)
      lines.push(`    let ${s}_owned_ptr = ${s}_owned.as_ptr();`)
      lines.push(`    let ${s}_oref: &str = black_box(${s}_owned.as_str());`)
      lines.push(`    print_bool(ptr::eq(${s}_owned_ptr, ${s}_oref.as_ptr()));`)
      lines.push(`    let ${s}_o1 = black_box(&${s}_oref[0..${utfLen}]);`)
      lines.push(`    let ${s}_o2 = black_box(&${s}_oref[${utfOff1}..${utfOff1 + utfLen}]);`)
      lines.push(`    let ${s}_o_end = black_box(&${s}_oref[${s}_oref.len()..]);`)
      lines.push(`    print_bool(${s}_o1 == ${s}_o2 && !ptr::eq(${s}_o1, ${s}_o2));`)
      lines.push(`    print_usize((${s}_o2.as_ptr() as usize) - (${s}_owned_ptr as usize));`)
      lines.push(`    print_i32(unsafe { ${s}_o_end.as_ptr().offset_from(${s}_owned_ptr) } as i32);`)
      lines.push(`    let (${s}_sp_l, ${s}_sp_r) = ${s}_oref.split_at(${utfOff1});`)
      lines.push(`    print_bool(ptr::eq(${s}_sp_l.as_ptr(), ${s}_owned_ptr));`)
      lines.push(`    print_usize((${s}_sp_r.as_ptr() as usize) - (${s}_owned_ptr as usize));`)
      lines.push(`    print_str(&format!("{}:{}:{}", ${s}_a1, ${s}_u2, ${s}_o2));`)

      const encChar = pick(['A', 'é', 'π', '日', '→', '🦀', '🚀', '𝄞'])
      lines.push(`    let mut ${s}_cbuf = black_box([0u8; 4]);`)
      lines.push(`    let ${s}_cbuf_ptr = ${s}_cbuf.as_ptr();`)
      lines.push(`    let ${s}_enc_mut: &mut str = '${encChar}'.encode_utf8(&mut ${s}_cbuf);`)
      lines.push(`    let ${s}_enc_ref: &str = black_box(&*${s}_enc_mut);`)
      lines.push(`    print_bool(ptr::eq(${s}_enc_ref.as_ptr(), ${s}_cbuf_ptr));`)
      lines.push(`    print_usize(${s}_enc_ref.len());`)
      lines.push(`    print_str(${s}_enc_ref);`)

      const f64Str = pick(['-12.75', '3.14159265', '0.125', '-0.0', '1.25e3', '42.625'])
      const f32Str = pick(['-3.5', '0.25', '128.125', '-0.0', '2.5e2', '7.75'])
      const numBase = `a=${f64Str};b=${f32Str};end`
      const f64Start = 2
      const f64End = f64Start + f64Str.length
      const f32Start = f64End + 3
      const f32End = f32Start + f32Str.length
      lines.push(`    let ${s}_nums: &str = black_box("${numBase}");`)
      lines.push(`    let ${s}_pf64 = f64::from_str(black_box(&${s}_nums[${f64Start}..${f64End}])).unwrap();`)
      lines.push(`    let ${s}_pf32 = f32::from_str(black_box(&${s}_nums[${f32Start}..${f32End}])).unwrap();`)
      lines.push(`    print_f64(${s}_pf64);`)
      lines.push(`    print_u64(${s}_pf64.to_bits());`)
      lines.push(`    print_f64(${s}_pf32 as f64);`)
      lines.push(`    print_u32(${s}_pf32.to_bits());`)
      addSection('fat_str_ops', lines)
    },

    // 8: BTreeMap<&str, i32> & BTreeSet<&str> key provenance + BTreeMap<String, i32> lookup by &str
    () => {
      const lines = []
      const s = name()
      const asc = pick(asciiStrSpecs)
      const ascBase = `${asc.tok}${asc.sep1}${asc.tok}${asc.sep2}${asc.tok}:${asc.other}`
      const ascLen = utf8ByteLen(asc.tok)
      const ascOff1 = ascLen + utf8ByteLen(asc.sep1)
      const ascOff2 = ascOff1 + ascLen + utf8ByteLen(asc.sep2)
      const ascOtherOff = ascOff2 + ascLen + 1
      const ascOtherLen = utf8ByteLen(asc.other)

      const utf = pick(utf8StrSpecs)
      const utfBase = `${utf.tok}${utf.sep1}${utf.tok}${utf.sep2}${utf.tok}|${utf.other}`
      const utfLen = utf8ByteLen(utf.tok)
      const utfOff1 = utfLen + utf8ByteLen(utf.sep1)
      const utfOff2 = utfOff1 + utfLen + utf8ByteLen(utf.sep2)
      const utfOtherOff = utfOff2 + utfLen + 1
      const utfOtherLen = utf8ByteLen(utf.other)

      const mv1 = int(-200, 200)
      const mv2 = int(-200, 200)
      const mv3 = int(-200, 200)
      lines.push(`    let ${s}_asc: &str = black_box("${ascBase}");`)
      lines.push(`    let ${s}_a1 = black_box(&${s}_asc[0..${ascLen}]);`)
      lines.push(`    let ${s}_a2 = black_box(&${s}_asc[${ascOff1}..${ascOff1 + ascLen}]);`)
      lines.push(`    let ${s}_a3 = black_box(&${s}_asc[${ascOff2}..${ascOff2 + ascLen}]);`)
      lines.push(`    let ${s}_a_other = black_box(&${s}_asc[${ascOtherOff}..${ascOtherOff + ascOtherLen}]);`)
      lines.push(`    let ${s}_utf: &str = black_box("${utfBase}");`)
      lines.push(`    let ${s}_u1 = black_box(&${s}_utf[0..${utfLen}]);`)
      lines.push(`    let ${s}_u2 = black_box(&${s}_utf[${utfOff1}..${utfOff1 + utfLen}]);`)
      lines.push(`    let ${s}_u3 = black_box(&${s}_utf[${utfOff2}..${utfOff2 + utfLen}]);`)
      lines.push(`    let ${s}_u_other = black_box(&${s}_utf[${utfOtherOff}..${utfOtherOff + utfOtherLen}]);`)
      lines.push(`    let mut ${s}_rmap: BTreeMap<&str, i32> = BTreeMap::new();`)
      lines.push(`    ${s}_rmap.insert(${s}_a2, ${mv1}i32);`)
      lines.push(`    ${s}_rmap.insert(${s}_a_other, ${mv2}i32);`)
      lines.push(`    ${s}_rmap.insert(${s}_u3, ${mv3}i32);`)
      lines.push(`    let (&${s}_rk, &${s}_rv) = ${s}_rmap.get_key_value(${s}_a1).unwrap();`)
      lines.push(`    print_i32(${s}_rv);`)
      lines.push(`    print_bool(ptr::eq(${s}_rk, ${s}_a2));`)
      lines.push(`    print_bool(!ptr::eq(${s}_rk, ${s}_a1));`)
      lines.push(`    print_usize(str_sub_offset(${s}_asc, ${s}_rk));`)
      lines.push(`    let (&${s}_uk, &${s}_uv) = ${s}_rmap.get_key_value(${s}_u1).unwrap();`)
      lines.push(`    print_i32(${s}_uv);`)
      lines.push(`    print_bool(ptr::eq(${s}_uk, ${s}_u3));`)
      lines.push(`    print_usize(str_sub_offset(${s}_utf, ${s}_uk));`)

      lines.push(`    let mut ${s}_smap: BTreeMap<String, i32> = BTreeMap::new();`)
      lines.push(`    ${s}_smap.insert(String::from(${s}_a1), ${mv1}i32);`)
      lines.push(`    ${s}_smap.insert(String::from(${s}_u1), ${mv3}i32);`)
      lines.push(`    ${s}_smap.insert(String::from(${s}_u_other), ${mv2}i32);`)
      lines.push(`    if let Some(slot) = ${s}_smap.get_mut(${s}_a3) { *slot = slot.wrapping_add(11); }`)
      lines.push(`    print_i32(*${s}_smap.get(${s}_a2).unwrap());`)
      lines.push(`    print_i32(*${s}_smap.get(${s}_u2).unwrap());`)
      lines.push(`    print_bool(${s}_smap.contains_key(${s}_u3));`)
      lines.push(`    print_bool(${s}_smap.contains_key("__missing__"));`)
      addSection('fat_str_maps', lines)
    },

    // 9: Deep recursive `Box<T>` trees (depth 18..26), `Drop` counting, `BTreeSet` set ops, & `Result<Impossible, E>`
    () => {
      const lines = []
      const t = name()
      const depth = int(18, 26)
      const tSeed = int(1, 0x7fff_ffff)
      const delta = int(-15, 15)
      const flipMod = int(2, 7)
      lines.push(`    TREE_DROPS.store(0, Ordering::Relaxed);`)
      lines.push(`    let mut ${t}_tree = build_deep_tree(${depth}u32, ${tSeed}u32);`)
      lines.push(`    print_u32(tree_depth(&${t}_tree));`)
      lines.push(`    print_i32(tree_sum(&${t}_tree));`)
      lines.push(`    tree_mutate(&mut ${t}_tree, ${delta}i32, ${flipMod}i32);`)
      lines.push(`    print_u32(tree_depth(&${t}_tree));`)
      lines.push(`    print_i32(tree_sum(&${t}_tree));`)
      lines.push(`    let mut ${t}_set_a: BTreeSet<i32> = BTreeSet::new();`)
      lines.push(`    tree_collect_set(&${t}_tree, &mut ${t}_set_a);`)
      lines.push(`    print_usize(TREE_DROPS.load(Ordering::Relaxed));`)
      lines.push(`    drop(${t}_tree);`)
      lines.push(`    print_usize(TREE_DROPS.load(Ordering::Relaxed));`)

      const sharedAB = Array.from({ length: int(2, 4) }, () => int(-15, 15))
      const extraA = Array.from({ length: int(4, 7) }, () => int(-20, 20))
      const valsB = Array.from({ length: int(8, 13) }, () => int(-20, 20))
      lines.push(`    for x in [${[...sharedAB, ...extraA].map((v) => `${v}i32`).join(', ')}] { ${t}_set_a.insert(x); }`)
      lines.push(`    let mut ${t}_set_b: BTreeSet<i32> = BTreeSet::new();`)
      lines.push(`    for x in [${[...sharedAB, ...valsB].map((v) => `${v}i32`).join(', ')}] { ${t}_set_b.insert(x); }`)
      lines.push(`    let ${t}_u_cnt = ${t}_set_a.union(&${t}_set_b).count();`)
      lines.push(`    let ${t}_u_sum = ${t}_set_a.union(&${t}_set_b).copied().fold(0i32, |a, b| a.wrapping_mul(3).wrapping_add(b));`)
      lines.push(`    let ${t}_i_sum = ${t}_set_a.intersection(&${t}_set_b).copied().fold(0i32, |a, b| a.wrapping_mul(5).wrapping_add(b));`)
      lines.push(`    let ${t}_d_sum = ${t}_set_a.difference(&${t}_set_b).copied().fold(0i32, |a, b| a.wrapping_mul(7).wrapping_add(b));`)
      lines.push(`    let ${t}_s_sum = ${t}_set_a.symmetric_difference(&${t}_set_b).copied().fold(0i32, |a, b| a.wrapping_mul(11).wrapping_add(b));`)
      lines.push(`    print_usize(${t}_u_cnt);`)
      lines.push(`    print_i32(${t}_u_sum);`)
      lines.push(`    print_i32(${t}_i_sum);`)
      lines.push(`    print_i32(${t}_d_sum);`)
      lines.push(`    print_i32(${t}_s_sum);`)
      lines.push(`    print_bool(${t}_set_a.is_subset(&${t}_set_b));`)
      lines.push(`    print_bool(${t}_set_a.is_superset(&${t}_set_b));`)
      lines.push(`    print_bool(${t}_set_a.is_disjoint(&${t}_set_b));`)
      lines.push(`    print_i32(${t}_set_b.pop_first().unwrap_or(-9999));`)
      lines.push(`    print_i32(${t}_set_b.pop_last().unwrap_or(-9999));`)
      lines.push(`    print_usize(${t}_set_b.len());`)

      const err1 = int(-500, 500)
      const err2 = int(-500, 500)
      const bias = int(-50, 50)
      const pairA = int(-300, 300)
      const pairB = int(1, 5000)
      lines.push(`    let ${t}_imp1 = black_box(fail_impossible::<i32>(${err1}i32));`)
      lines.push(`    print_bool(${t}_imp1.is_ok());`)
      lines.push(`    print_bool(${t}_imp1.is_err());`)
      lines.push(`    print_i32(${t}_imp1.unwrap_err());`)
      lines.push(`    let (${t}_ok2, ${t}_err2, ${t}_code2) = inspect_impossible(black_box(fail_impossible::<String>(${err2}i32)), |e| e.wrapping_mul(3).wrapping_add(7));`)
      lines.push(`    print_bool(${t}_ok2);`)
      lines.push(`    print_bool(${t}_err2);`)
      lines.push(`    print_i32(${t}_code2);`)
      lines.push(`    let ${t}_sink_res = black_box(invoke_sink(RejectSink { bias: ${bias}i32 }, ${err1}i32));`)
      lines.push(`    let ${t}_mapped = ${t}_sink_res.map_err(|e| e.wrapping_sub(9));`)
      lines.push(`    print_bool(${t}_mapped.is_err());`)
      lines.push(`    match ${t}_mapped {`)
      lines.push(`        Ok(imp) => match imp._void {},`)
      lines.push(`        Err(v) => print_i32(v),`)
      lines.push(`    }`)
      lines.push(`    let ${t}_void_res = black_box(fail_void_pair(${pairA}i32, ${pairB}u32));`)
      lines.push(`    print_bool(${t}_void_res.is_err());`)
      lines.push(`    match ${t}_void_res {`)
      lines.push(`        Ok(v) => match v {},`)
      lines.push(`        Err((a, b)) => { print_i32(a); print_u32(b); }`)
      lines.push(`    }`)
      lines.push(`    let ${t}_opt_imp: Option<Impossible<i32>> = black_box(None);`)
      lines.push(`    print_bool(${t}_opt_imp.is_none());`)
      lines.push(`    print_bool(${t}_opt_imp.is_some());`)
      addSection('tree_set_imp', lines)
    },
  ]

  // Exercise all 10 Phase 5 architectural surface sections on every family-i seed.
  for (let i = 0; i < recipes.length; i += 1) recipes[i]()

  return {
    body: entryLines.join('\n'),
    items: items + '\n' + fnDefs.join('\n'),
    abort: false,
    usesAlloc: true,
  }
}

// ---------------------------------------------------------------------------- family j

function familyJ() {
  const soaFieldPool = [
    { name: 'f0', ty: 'i32', init: () => `${int(-200, 200)}i32`, read: (r) => `${r}.f0`, mutate: (r) => `${r}.f0 = ${r}.f0.wrapping_add(delta);` },
    { name: 'f1', ty: 'u32', init: () => `${int(1, 500)}u32`, read: (r) => `${r}.f1 as i32`, mutate: (r) => `${r}.f1 = ${r}.f1.wrapping_add(3);` },
    { name: 'f2', ty: 'f64', init: () => `${int(-40, 40)} as f64 * 0.25f64`, read: (r) => `${r}.f2 as i32`, mutate: (r) => `${r}.f2 += 0.5f64;` },
    { name: 'f3', ty: 'bool', init: () => (chance(0.5) ? 'true' : 'false'), read: (r) => `if ${r}.f3 { 1i32 } else { 0i32 }`, mutate: (r) => `${r}.f3 = !${r}.f3;` },
    { name: 'f4', ty: 'i16', init: () => `${int(-120, 120)}i16`, read: (r) => `${r}.f4 as i32`, mutate: (r) => `${r}.f4 = ${r}.f4.wrapping_add(2);` },
    { name: 'f5', ty: 'u16', init: () => `${int(1, 300)}u16`, read: (r) => `${r}.f5 as i32`, mutate: (r) => `${r}.f5 = ${r}.f5.wrapping_add(5);` },
    { name: 'f6', ty: 'f32', init: () => `${int(-20, 20)} as f32 * 0.5f32`, read: (r) => `${r}.f6 as i32`, mutate: (r) => `${r}.f6 += 0.25f32;` },
    { name: 'f7', ty: 'u8', init: () => `${int(1, 200)}u8`, read: (r) => `${r}.f7 as i32`, mutate: (r) => `${r}.f7 = ${r}.f7.wrapping_add(1);` },
  ]
  const soaFieldCount = int(2, 8)
  const soaFields = soaFieldPool.slice(0, soaFieldCount)
  const unrollTrip = int(2, 10)

  const flatSoaDef = `#[derive(Clone, Copy)]
struct FlatSoa {
${soaFields.map((f) => `    ${f.name}: ${f.ty},`).join('\n')}
}`

  const items = `
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::hint::black_box;

// --- 1. soa_vec (strictly non-escaping Vec<FlatSoa> + slices) ---
${flatSoaDef}

#[inline(never)]
fn j_soa_mutate(recs: &mut [FlatSoa], delta: i32) {
    let mut i = 0usize;
    while i < recs.len() {
        let r = &mut recs[i];
${soaFields.map((f) => `        ${f.mutate('r')}`).join('\n')}
        i += 1;
    }
}

#[inline(never)]
fn j_soa_checksum(recs: &[FlatSoa]) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < recs.len() {
        let r = &recs[i];
${soaFields.map((f) => `        acc = acc.wrapping_mul(13).wrapping_add(${f.read('r')});`).join('\n')}
        i += 1;
    }
    acc
}

// --- 2. enum_repr (NullNiche, SentinelNiche, IntTag, negative #[repr(i32)], Drop overwrites) ---
#[derive(Clone, Copy)]
struct JSmallPair {
    a: i32,
    b: u32,
}

#[derive(Clone, Copy)]
enum JMaybePair {
    Empty,
    Present(JSmallPair),
}

#[derive(Clone, Copy)]
enum JNestedOpt {
    Absent,
    Inner(Option<i32>),
}

#[repr(i32)]
#[derive(Clone, Copy, PartialEq)]
enum JSignedCode {
    NegBig = -1000,
    NegTwo = -2,
    NegOne = -1,
    Zero = 0,
    PosOne = 1,
    PosFortyTwo = 42,
}

#[derive(Clone, Copy)]
enum JWideImm {
    W0,
    W1(i32),
    W2(u32, i32),
    W3,
    W4(bool),
    W5(i32, u32),
}

struct JDropToken {
    id: i32,
}

impl Drop for JDropToken {
    fn drop(&mut self) {
        print_i32(self.id);
    }
}

enum JDropEnum {
    Idle,
    Single(JDropToken),
    Tagged(JDropToken, i32),
    Dual { left: JDropToken, right: JDropToken },
}

#[inline(never)]
fn j_eval_maybe_pair(m: JMaybePair) -> i32 {
    match m {
        JMaybePair::Empty => -1,
        JMaybePair::Present(p) => p.a.wrapping_add(p.b as i32),
    }
}

#[inline(never)]
fn j_eval_nested_opt(n: JNestedOpt) -> i32 {
    match n {
        JNestedOpt::Absent => -999,
        JNestedOpt::Inner(None) => -1,
        JNestedOpt::Inner(Some(v)) => v.wrapping_mul(3),
    }
}

#[inline(never)]
fn j_eval_signed_code(c: JSignedCode) -> i32 {
    let raw = c as i32;
    match c {
        JSignedCode::NegBig => raw.wrapping_sub(7),
        JSignedCode::NegTwo => raw.wrapping_mul(5),
        JSignedCode::NegOne => raw.wrapping_add(11),
        JSignedCode::Zero => 100,
        JSignedCode::PosOne => raw.wrapping_add(200),
        JSignedCode::PosFortyTwo => raw.wrapping_mul(2),
    }
}

#[inline(never)]
fn j_eval_wide_imm(w: JWideImm) -> i32 {
    match w {
        JWideImm::W0 => 1,
        JWideImm::W1(a) => a.wrapping_add(2),
        JWideImm::W2(a, b) => (a as i32).wrapping_add(b),
        JWideImm::W3 => 3,
        JWideImm::W4(b) => if b { 4 } else { -4 },
        JWideImm::W5(a, b) => a.wrapping_sub(b as i32),
    }
}

#[inline(never)]
fn j_overwrite_drop_enum(slot: &mut JDropEnum, step: i32) -> i32 {
    let prev = match slot {
        JDropEnum::Idle => 0,
        JDropEnum::Single(t) => t.id,
        JDropEnum::Tagged(t, k) => t.id.wrapping_add(*k),
        JDropEnum::Dual { left, right } => left.id.wrapping_add(right.id),
    };
    *slot = match step & 3 {
        0 => JDropEnum::Single(JDropToken { id: 100 + step }),
        1 => JDropEnum::Tagged(JDropToken { id: 200 + step }, step.wrapping_mul(7)),
        2 => JDropEnum::Dual {
            left: JDropToken { id: 300 + step },
            right: JDropToken { id: 400 + step },
        },
        _ => JDropEnum::Idle,
    };
    prev
}

// --- 3. abi_flat (multi-hop &mut + mutual recursion spill registers $rN + mixed return) ---
#[derive(Clone, Copy)]
struct JFlatAcc {
    a: i32,
    b: u32,
    c: i32,
}

#[inline(never)]
fn j_flat_hop2(p: &mut JFlatAcc, q: &mut JFlatAcc, k: i32) -> (i32, u32) {
    let tmp = p.a.wrapping_add(q.c).wrapping_add(k);
    p.a = p.a.wrapping_add(k);
    p.b = p.b.wrapping_add(q.b ^ 0x55);
    q.c = q.c.wrapping_sub(tmp);
    (tmp, p.b.wrapping_add(q.b))
}

#[inline(never)]
fn j_flat_hop1(x: &mut JFlatAcc, y: &mut JFlatAcc, k: i32) -> JFlatAcc {
    let (s, u) = j_flat_hop2(x, y, k.wrapping_add(3));
    let (s2, u2) = j_flat_hop2(y, x, s ^ k);
    x.c = x.c.wrapping_add(s2);
    JFlatAcc {
        a: s.wrapping_add(s2),
        b: u.wrapping_add(u2),
        c: x.c.wrapping_add(y.a),
    }
}

#[inline(never)]
fn j_flat_rec_a(acc: &mut JFlatAcc, other: &mut JFlatAcc, depth: u32) -> JFlatAcc {
    if depth == 0 {
        acc.a = acc.a.wrapping_add(1);
        return JFlatAcc {
            a: acc.a.wrapping_add(other.a),
            b: acc.b ^ other.b,
            c: acc.c.wrapping_add(other.c),
        };
    }
    acc.a = acc.a.wrapping_add(depth as i32);
    let mid = j_flat_rec_b(other, acc, depth - 1);
    acc.b = acc.b.wrapping_add(mid.b);
    acc.c = acc.c.wrapping_add(mid.a);
    JFlatAcc {
        a: mid.a.wrapping_add(acc.a),
        b: acc.b,
        c: mid.c.wrapping_sub(acc.c),
    }
}

#[inline(never)]
fn j_flat_rec_b(lhs: &mut JFlatAcc, rhs: &mut JFlatAcc, depth: u32) -> JFlatAcc {
    if depth == 0 {
        rhs.b = rhs.b.wrapping_add(7);
        return JFlatAcc {
            a: lhs.a.wrapping_sub(rhs.a),
            b: lhs.b.wrapping_add(rhs.b),
            c: lhs.c ^ rhs.c,
        };
    }
    lhs.c = lhs.c.wrapping_add((depth as i32).wrapping_mul(3));
    let sub = j_flat_rec_a(rhs, lhs, depth - 1);
    lhs.a = lhs.a.wrapping_add(sub.c);
    JFlatAcc {
        a: sub.a.wrapping_add(lhs.a),
        b: sub.b ^ lhs.b,
        c: sub.c.wrapping_add(rhs.c),
    }
}

// --- 4. loop_opt (unroll 2..10, hot/cold BCE, u32_demote, memchr->indexOf, copyWithin) ---
#[inline(never)]
fn j_unroll_fixed(arr: &mut [u32; ${unrollTrip}], k: u32) -> u32 {
    let mut acc = k;
    let mut i = 0usize;
    while i < ${unrollTrip} {
        let v = arr[i].wrapping_mul(3).wrapping_add(k ^ (i as u32));
        acc = acc.wrapping_add(v);
        i += 1;
    }
    arr[0] = arr[0].wrapping_add(acc);
    acc
}

#[inline(never)]
fn j_bce_hot_cold(a: &[i32], b: &[i32], n: usize) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < n {
        acc = acc.wrapping_add(a[i].wrapping_mul(b[i + 1]));
        i += 1;
    }
    acc
}

#[inline(never)]
fn j_bce_cold_fallback(a: &[i32], b: &[i32], n: usize, limit: usize) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < n {
        if i >= limit {
            break;
        }
        acc = acc.wrapping_add(a[i].wrapping_add(b[i + 1]));
        i += 1;
    }
    acc
}

#[inline(never)]
fn j_u32_demote_stress(table: &mut [u32; 8], init_x: u32, init_y: u32) -> (u32, bool, u32) {
    let mut x = init_x;
    let mut y = init_y;
    let mut cmp_hits = 0u32;
    let mut i = 0u32;
    while i < 16 {
        let idx = (x & 7) as usize;
        let t = table[idx];
        x = x.wrapping_add(y).rotate_left(7) ^ t;
        y = y.wrapping_mul(0x9e37_79b1u32).wrapping_add(x);
        if x > y {
            cmp_hits = cmp_hits.wrapping_add(1);
        }
        if y >= 0x8000_0000u32 {
            table[(y & 7) as usize] = x ^ y;
        }
        i += 1;
    }
    let high_bit_gt = x > 0x7fff_ffffu32;
    (x.wrapping_add(y), high_bit_gt, cmp_hits)
}

#[inline(never)]
fn j_scan_byte_vec(needle: u8, pad: u8) -> usize {
    let mut hay: Vec<u8> = Vec::with_capacity(12);
    hay.push(pad);
    hay.push(b'b');
    hay.push(b'c');
    hay.push(b'\\n');
    hay.push(b'd');
    hay.push(b'e');
    hay.push(b'x');
    hay.push(b'\\n');
    hay.push(b'z');
    let mut i = 0usize;
    while i < hay.len() {
        if hay[i] == needle {
            break;
        }
        i += 1;
    }
    i
}

#[inline(never)]
fn j_scan_str_newline(s: &str) -> usize {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'\\n' {
            break;
        }
        i += 1;
    }
    let mut acc = i;
    if i < n {
        acc = acc.wrapping_add(100);
    }
    acc.wrapping_add(s.find('\\n').unwrap_or(n))
}

#[inline(never)]
fn j_vec_trim_head(mut v: Vec<u8>, h: usize) -> Vec<u8> {
    if h < v.len() {
        v = v[h..].to_vec();
    }
    v
}

// --- 5. post_opt (f64 sign/min/max, slice SROA, swap elision, ASCII LUT, switch, i64 divrem, coalesce) ---
#[inline(never)]
fn j_f64_sign_and_minmax(x: f64, y: f64) -> (bool, bool, f64, f64) {
    let sn = x.is_sign_negative();
    let sp = x.is_sign_positive();
    let lo = x.min(y);
    let hi = x.max(y);
    (sn, sp, lo, hi)
}

#[inline(never)]
fn j_slice_sroa_step(data: &[i32], lo: usize, hi: usize) -> i32 {
    let sub = &data[lo..hi];
    let first = sub[0];
    let last = sub[sub.len() - 1];
    first.wrapping_mul(3).wrapping_add(last)
}

#[derive(Clone, Copy)]
struct JSwapElem {
    x: i32,
    y: i32,
    z: u32,
}

#[inline(never)]
fn j_swap_copy_structs(arr: &mut [JSwapElem; 6], a: usize, b: usize) {
    arr.swap(a, b);
    arr.swap(b, (a + 1) % 6);
}

#[inline(never)]
fn j_is_ascii_delim(b: u8) -> bool {
    b == b' '
        || b == b'\\t'
        || b == b'\\n'
        || b == b'\\r'
        || b == b','
        || b == b';'
        || b == b':'
        || b == b'='
        || b == b'('
        || b == b')'
        || b == b'['
        || b == b']'
}

#[inline(never)]
fn j_chained_str_eq(s: &str) -> i32 {
    if s == "alpha" {
        11
    } else if s == "beta" {
        22
    } else if s == "gamma" {
        33
    } else if s == "delta" {
        44
    } else if s == "epsilon" {
        55
    } else if s == "zeta" {
        66
    } else {
        -1
    }
}

#[inline(never)]
fn j_chained_int_eq(x: i32) -> i32 {
    if x == 10 {
        1
    } else if x == 20 {
        2
    } else if x == 30 {
        3
    } else if x == 40 {
        4
    } else if x == 50 {
        5
    } else if x == 60 {
        6
    } else {
        0
    }
}

#[inline(never)]
fn j_i64_divrem(a: i64, b: i64) -> (i64, i64) {
    let q = a / b;
    let r = a % b;
    (q, r)
}

#[inline(never)]
fn j_u64_divrem(a: u64, b: u64) -> (u64, u64) {
    let q = a / b;
    let r = a % b;
    (q, r)
}

#[inline(never)]
fn j_rec_coalesce(depth: u32, x: i32) -> i32 {
    let t0 = x.wrapping_add(1);
    let t1 = t0.wrapping_mul(3);
    let t2 = t1 ^ 0x5a5a;
    let t3 = t2.wrapping_sub(7);
    let t4 = t3.wrapping_add(depth as i32);
    let t5 = t4.rotate_left(3);
    if depth == 0 {
        return t5;
    }
    let sub = j_rec_coalesce(depth - 1, t5);
    let u0 = sub.wrapping_add(x);
    let u1 = u0.wrapping_mul(5);
    let u2 = u1 ^ t5;
    let u3 = u2.wrapping_add(13);
    let u4 = u3.wrapping_sub(depth as i32);
    let u5 = u4.rotate_right(2);
    u5
}

// --- 6. fat_str (region-scoped selective &str pointer/offset provenance across subslices & BTreeMap) ---
#[inline(never)]
fn j_str_rel_offset(whole: &str, sub: &str) -> usize {
    (sub.as_ptr() as usize).wrapping_sub(whole.as_ptr() as usize)
}

#[inline(never)]
fn j_fat_str_section() {
    let j_whole: &str = black_box("aa:bb:aa:cc:bb:aa");
    let mut j_smap: BTreeMap<&str, i32> = BTreeMap::new();
    let mut j_off_acc = 0usize;
    for (idx, part) in j_whole.split(':').enumerate() {
        let rel = j_str_rel_offset(j_whole, part);
        j_off_acc = j_off_acc.wrapping_mul(31).wrapping_add(rel).wrapping_add(idx);
        *j_smap.entry(part).or_insert(0) += (rel as i32) + 1;
    }
    print_usize(j_off_acc);
    for (&k, &v) in &j_smap {
        print_str(k);
        print_i32(v);
    }
}
`

  const lines = []
  const soaCount = int(6, 10)
  lines.push(`    // 1. soa_vec`)
  lines.push(`    let mut j_soa: Vec<FlatSoa> = Vec::with_capacity(${soaCount + 4});`)
  for (let i = 0; i < soaCount; i += 1) {
    lines.push(`    j_soa.push(FlatSoa { ${soaFields.map((f) => `${f.name}: ${f.init()}`).join(', ')} });`)
  }
  lines.push(`    j_soa.reserve(8);`)
  lines.push(`    j_soa_mutate(&mut j_soa, ${int(-15, 15)}i32);`)
  lines.push(`    print_i32(j_soa_checksum(&j_soa));`)
  lines.push(`    print_i32(j_soa_checksum(&j_soa[1..j_soa.len() - 1]));`)
  lines.push(`    if let Some(popped) = j_soa.pop() {`)
  lines.push(`        print_i32(${soaFields[0].read('popped')});`)
  lines.push(`        print_i32(${soaFields[1].read('popped')});`)
  lines.push(`    }`)
  lines.push(`    print_usize(j_soa.len());`)

  lines.push(`    // 2. enum_repr`)
  lines.push(`    let j_opt1: Option<i32> = black_box(Some(${int(-100, 100)}i32));`)
  lines.push(`    let j_opt2: Option<i32> = black_box(None);`)
  lines.push(`    print_i32(j_opt1.unwrap_or(-7));`)
  lines.push(`    print_i32(j_opt2.unwrap_or(-7));`)
  lines.push(`    print_i32(j_eval_maybe_pair(black_box(JMaybePair::Empty)));`)
  lines.push(`    print_i32(j_eval_maybe_pair(black_box(JMaybePair::Present(JSmallPair { a: ${int(-50, 50)}, b: ${int(1, 50)}u32 }))));`)
  lines.push(`    let j_oo_a: Option<Option<i32>> = black_box(None);`)
  lines.push(`    let j_oo_b: Option<Option<i32>> = black_box(Some(None));`)
  lines.push(`    let j_oo_c: Option<Option<i32>> = black_box(Some(Some(${int(-80, 80)}i32)));`)
  lines.push(`    for oo in [j_oo_a, j_oo_b, j_oo_c] {`)
  lines.push(`        match oo {`)
  lines.push(`            None => print_i32(-100),`)
  lines.push(`            Some(None) => print_i32(-10),`)
  lines.push(`            Some(Some(v)) => print_i32(v),`)
  lines.push(`        }`)
  lines.push(`    }`)
  lines.push(`    print_i32(j_eval_nested_opt(black_box(JNestedOpt::Absent)));`)
  lines.push(`    print_i32(j_eval_nested_opt(black_box(JNestedOpt::Inner(None))));`)
  lines.push(`    print_i32(j_eval_nested_opt(black_box(JNestedOpt::Inner(Some(${int(-40, 40)}i32)))));`)
  lines.push(`    for code in black_box([JSignedCode::NegBig, JSignedCode::NegTwo, JSignedCode::NegOne, JSignedCode::Zero, JSignedCode::PosOne, JSignedCode::PosFortyTwo]) {`)
  lines.push(`        print_i32(j_eval_signed_code(code));`)
  lines.push(`    }`)
  lines.push(`    for w in black_box([JWideImm::W0, JWideImm::W1(${int(-30, 30)}), JWideImm::W2(${int(1, 40)}u32, ${int(-30, 30)}), JWideImm::W3, JWideImm::W4(true), JWideImm::W5(${int(-20, 20)}, ${int(1, 20)}u32)]) {`)
  lines.push(`        print_i32(j_eval_wide_imm(w));`)
  lines.push(`    }`)
  lines.push(`    {`)
  lines.push(`        let mut j_de = JDropEnum::Idle;`)
  lines.push(`        for step in 0..8i32 {`)
  lines.push(`            print_i32(j_overwrite_drop_enum(&mut j_de, step));`)
  lines.push(`        }`)
  lines.push(`    }`)

  lines.push(`    // 3. abi_flat`)
  lines.push(`    let mut j_fa = black_box(JFlatAcc { a: ${int(-50, 50)}, b: ${int(1, 100)}u32, c: ${int(-50, 50)} });`)
  lines.push(`    let mut j_fb = black_box(JFlatAcc { a: ${int(-50, 50)}, b: ${int(1, 100)}u32, c: ${int(-50, 50)} });`)
  lines.push(`    let j_hop_out = j_flat_hop1(&mut j_fa, &mut j_fb, ${int(-20, 20)}i32);`)
  lines.push(`    print_i32(j_hop_out.a);`)
  lines.push(`    print_u32(j_hop_out.b);`)
  lines.push(`    print_i32(j_hop_out.c);`)
  lines.push(`    let j_rec_out = j_flat_rec_a(&mut j_fa, &mut j_fb, ${int(3, 5)}u32);`)
  lines.push(`    print_i32(j_rec_out.a);`)
  lines.push(`    print_u32(j_rec_out.b);`)
  lines.push(`    print_i32(j_rec_out.c);`)
  lines.push(`    print_i32(j_fa.a.wrapping_add(j_fb.c));`)

  lines.push(`    // 4. loop_opt`)
  const unrollInit = Array.from({ length: unrollTrip }, () => `${int(1, 5000)}u32`).join(', ')
  lines.push(`    let mut j_uarr = black_box([${unrollInit}]);`)
  lines.push(`    print_u32(j_unroll_fixed(&mut j_uarr, ${int(1, 999)}u32));`)
  lines.push(`    print_u32(j_uarr[0].wrapping_add(j_uarr[${unrollTrip - 1}]));`)
  const bceLen = int(12, 16)
  const bceA = Array.from({ length: bceLen }, () => `${int(-40, 40)}i32`).join(', ')
  const bceB = Array.from({ length: bceLen + 1 }, () => `${int(-40, 40)}i32`).join(', ')
  lines.push(`    let j_bce_a = black_box(vec![${bceA}]);`)
  lines.push(`    let j_bce_b = black_box(vec![${bceB}]);`)
  lines.push(`    print_i32(j_bce_hot_cold(&j_bce_a, &j_bce_b, ${bceLen}));`)
  lines.push(`    print_i32(j_bce_hot_cold(&j_bce_a, &j_bce_b, 0));`)
  lines.push(`    print_i32(j_bce_hot_cold(&j_bce_a, &j_bce_b, 1));`)
  lines.push(`    // n > len forces pre-loop hot guard to fail and execute cold checked fallback safely`)
  lines.push(`    print_i32(j_bce_cold_fallback(&j_bce_a, &j_bce_b, ${bceLen + 5}, ${bceLen - 2}));`)
  const demoteInit = [
    '0x7fff_ffffu32',
    '0x8000_0000u32',
    '0xffff_ffffu32',
    `${int(1, 10000)}u32`,
    '0x8000_0001u32',
    '0x0000_0000u32',
    '0x7fff_fffeu32',
    `${int(100, 90000)}u32`,
  ]
  lines.push(`    let mut j_u32_tbl = black_box([${demoteInit.join(', ')}]);`)
  lines.push(`    let (j_du_v, j_du_gt, j_du_hits) = j_u32_demote_stress(&mut j_u32_tbl, black_box(0x7fff_fffeu32), black_box(0x8000_0001u32));`)
  lines.push(`    print_u32(j_du_v);`)
  lines.push(`    print_bool(j_du_gt);`)
  lines.push(`    print_u32(j_du_hits);`)
  lines.push(`    print_usize(j_scan_byte_vec(black_box(b'x'), black_box(b'a')));`)
  lines.push(`    print_usize(j_scan_byte_vec(black_box(b'Q'), black_box(b'a')));`)
  lines.push(`    let j_lines = black_box("abc\\ndex\\nz");`)
  lines.push(`    print_usize(j_scan_str_newline(j_lines));`)
  lines.push(`    print_usize(j_scan_str_newline(&j_lines[4..]));`)
  lines.push(`    let j_trimmed = j_vec_trim_head(black_box(vec![10u8, 20, 30, 40, 50, 60, 70, 80]), black_box(${int(2, 5)}));`)
  lines.push(`    print_usize(j_trimmed.len());`)
  lines.push(`    print_u32(j_trimmed.iter().copied().fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32)));`)

  lines.push(`    // 5. post_opt`)
  lines.push(`    for &(fx, fy) in black_box(&[(-0.0f64, 1.5f64), (0.0f64, -2.5f64), (-3.25f64, 4.75f64), (f64::INFINITY, -1.0f64), (f64::NEG_INFINITY, 1.0f64)]) {`)
  lines.push(`        let (sn, sp, lo, hi) = j_f64_sign_and_minmax(fx, fy);`)
  lines.push(`        print_bool(sn);`)
  lines.push(`        print_bool(sp);`)
  lines.push(`        print_f64(lo);`)
  lines.push(`        print_f64(hi);`)
  lines.push(`    }`)
  lines.push(`    print_i32(j_slice_sroa_step(&j_bce_a, 2, ${bceLen - 2}));`)
  lines.push(`    let mut j_swaps = black_box([`)
  for (let i = 0; i < 6; i += 1) {
    lines.push(`        JSwapElem { x: ${int(-50, 50)}, y: ${int(-50, 50)}, z: ${int(1, 50)}u32 },`)
  }
  lines.push(`    ]);`)
  lines.push(`    j_swap_copy_structs(&mut j_swaps, ${int(0, 2)}, ${int(3, 5)});`)
  lines.push(`    print_i32(j_swaps.iter().fold(0i32, |a, e| a.wrapping_mul(7).wrapping_add(e.x).wrapping_add(e.y).wrapping_add(e.z as i32)));`)
  lines.push(`    let mut j_delim_cnt = 0u32;`)
  lines.push(`    for b in 0u8..=255u8 {`)
  lines.push(`        if j_is_ascii_delim(black_box(b)) {`)
  lines.push(`            j_delim_cnt = j_delim_cnt.wrapping_add(b as u32).wrapping_add(1);`)
  lines.push(`        }`)
  lines.push(`    }`)
  lines.push(`    print_u32(j_delim_cnt);`)
  lines.push(`    for tok in black_box(["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "other"]) {`)
  lines.push(`        print_i32(j_chained_str_eq(tok));`)
  lines.push(`    }`)
  lines.push(`    for v in black_box([10i32, 20, 30, 40, 50, 60, 70]) {`)
  lines.push(`        print_i32(j_chained_int_eq(v));`)
  lines.push(`    }`)
  const divSign = chance(0.5) ? '-' : ''
  lines.push(`    let (j_iq, j_ir) = j_i64_divrem(black_box(${divSign}9_007_199_254_740_997i64), black_box(${int(3, 97)}i64));`)
  lines.push(`    print_i64(j_iq);`)
  lines.push(`    print_i64(j_ir);`)
  lines.push(`    let (j_uq, j_ur) = j_u64_divrem(black_box(18_014_398_509_481_991u64), black_box(${int(7, 131)}u64));`)
  lines.push(`    print_u64(j_uq);`)
  lines.push(`    print_u64(j_ur);`)
  lines.push(`    print_i32(j_rec_coalesce(black_box(${int(4, 6)}u32), black_box(${int(-50, 50)}i32)));`)

  lines.push(`    // 6. fat_str`)
  lines.push(`    j_fat_str_section();`)

  return { body: lines.join('\n'), items, abort: false, usesAlloc: true }
}

// ---------------------------------------------------------------------------- family k (post-Dec-16 surfaces)

function familyK() {
  const kA = int(2, 45)
  const kB = int(-25, 25) || 9
  const items = `
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::rc::{Rc, Weak};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::hint::black_box;
use core::mem::{self, ManuallyDrop};

#[derive(Clone)]
struct KCyclic {
    val: i32,
    me: Weak<KCyclic>,
}

trait KGenOp<T> {
    fn apply(&self, x: T) -> i64;
    fn id(&self) -> u32;
}

struct KAdd(i32);
struct KMul(i32);
struct KXor(i32);

impl KGenOp<i32> for KAdd {
    fn apply(&self, x: i32) -> i64 { x.wrapping_add(self.0) as i64 }
    fn id(&self) -> u32 { 1 }
}
impl KGenOp<u32> for KAdd {
    fn apply(&self, x: u32) -> i64 { x.wrapping_add(self.0 as u32) as i64 }
    fn id(&self) -> u32 { 11 }
}
impl KGenOp<i32> for KMul {
    fn apply(&self, x: i32) -> i64 { x.wrapping_mul(self.0) as i64 }
    fn id(&self) -> u32 { 2 }
}
impl KGenOp<u32> for KMul {
    fn apply(&self, x: u32) -> i64 { x.wrapping_mul((self.0.unsigned_abs()) | 1) as i64 }
    fn id(&self) -> u32 { 12 }
}
impl KGenOp<i32> for KXor {
    fn apply(&self, x: i32) -> i64 { (x ^ self.0) as i64 }
    fn id(&self) -> u32 { 3 }
}
impl KGenOp<u32> for KXor {
    fn apply(&self, x: u32) -> i64 { (x ^ (self.0 as u32)) as i64 }
    fn id(&self) -> u32 { 13 }
}

struct KGuard(i32);
impl Drop for KGuard {
    fn drop(&mut self) {
        print_i32(self.0);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KPrefixHead {
    tag: u32,
    val: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KPrefixOuter {
    head: KPrefixHead,
    extra: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union KCopyUnion {
    pair: [u32; 2],
    wide: u64,
}

union KDropUnion {
    raw: u32,
    guard: ManuallyDrop<KGuard>,
}
`

  const body = `    // 1. Rc::new_cyclic + Rc::make_mut + Weak
    let mut kr1 = Rc::new_cyclic(|me| KCyclic { val: black_box(${kA}i32), me: Weak::clone(me) });
    let kr2 = Rc::clone(&kr1);
    let kw = Rc::downgrade(&kr1);
    print_usize(Rc::strong_count(&kr1));
    print_i32(kr1.me.upgrade().map_or(-1, |u| u.val));
    Rc::make_mut(&mut kr1).val = kr1.val.wrapping_add(black_box(${kB}i32));
    print_bool(Rc::ptr_eq(&kr1, &kr2));
    print_i32(kr1.val);
    print_i32(kr2.val);
    Rc::make_mut(&mut kr1).val = kr1.val.wrapping_add(5);
    print_i32(kr1.val);
    drop(kr2);
    print_bool(kw.upgrade().is_none());

    // 2. Generic multi-impl traits (&dyn, Box<dyn>, Rc<dyn>)
    let ka = KAdd(${kA});
    let km = KMul(${kB});
    let kx = KXor(17);
    let dyn_i32: [&dyn KGenOp<i32>; 3] = [&ka, &km, &kx];
    let dyn_u32: [&dyn KGenOp<u32>; 3] = [&ka, &km, &kx];
    for o in dyn_i32 {
        print_i64(o.apply(black_box(13)));
        print_u32(o.id());
    }
    for o in dyn_u32 {
        print_i64(o.apply(black_box(29u32)));
        print_u32(o.id());
    }
    let kbox: Box<dyn KGenOp<i32>> = Box::new(KMul(7));
    let krc: Rc<dyn KGenOp<u32>> = Rc::new(KAdd(9));
    print_i64(kbox.apply(6) + krc.apply(10));

    // 3. Cell<Vec<T>> & Cell<String>
    let kcv: Cell<Vec<u32>> = Cell::new(vec![3u32, 7, 11]);
    let mut kv = kcv.take();
    print_usize(kv.len());
    kv.push(black_box(21u32));
    kv[0] = kv[0].wrapping_add(5);
    let kprev = kcv.replace(kv);
    print_usize(kprev.len());
    let kv2 = kcv.take();
    print_u32(kv2.iter().copied().fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(b)));
    kcv.set(kv2);
    let kcs: Cell<String> = Cell::new(String::from("k:ö"));
    let mut ks = kcs.take();
    ks.push_str(":🪐");
    print_str(&ks);
    kcs.set(ks);

    // 4. BTreeMap mem::take & ZST () keys
    let mut kbm_z: BTreeMap<(), i64> = BTreeMap::new();
    kbm_z.insert((), black_box(${kA}i64));
    print_i64(kbm_z.get(&()).copied().unwrap_or(-1));
    *kbm_z.entry(()).or_insert(0) += black_box(${kB}i64);
    print_usize(kbm_z.len());
    let kbm_z_taken = mem::take(&mut kbm_z);
    print_usize(kbm_z.len());
    print_i64(kbm_z_taken.get(&()).copied().unwrap_or(-9));
    let mut kbs_z: BTreeSet<()> = BTreeSet::new();
    print_bool(kbs_z.insert(()));
    print_bool(kbs_z.insert(()));
    let kbs_taken = mem::take(&mut kbs_z);
    print_usize(kbs_z.len());
    print_usize(kbs_taken.len());

    // 5. #[repr(C)] prefix casts with write sandwiched between reads
    let mut ko = black_box(KPrefixOuter {
        head: KPrefixHead { tag: 9, val: ${kA} },
        extra: 0x2000_0000_0003u64,
    });
    let kr_before = unsafe { (&*((&ko as *const KPrefixOuter) as *const KPrefixHead)).val };
    print_i32(kr_before);
    unsafe {
        let hp = &mut *((&mut ko as *mut KPrefixOuter) as *mut KPrefixHead);
        hp.val = hp.val.wrapping_add(black_box(${kB}));
        hp.tag = hp.tag.wrapping_add(4);
    }
    print_u32(ko.head.tag);
    print_i32(ko.head.val);
    print_u64(ko.extra);

    // 6. In-place union writes (Copy + ManuallyDrop<Drop>)
    let mut ku = KCopyUnion { pair: [ko.head.tag, ko.head.val as u32] };
    unsafe { print_u32(ku.pair[0]); print_u32(ku.pair[1]); }
    ku.wide = (((${kA}u64) + 5) << 32) | (ko.head.tag as u64);
    unsafe { print_u64(ku.wide); }
    ku.pair = [11u32, 22u32];
    unsafe { print_u32(ku.pair[0]); print_u32(ku.pair[1]); }
    let mut kdu = KDropUnion { raw: 77 };
    unsafe { print_u32(kdu.raw); }
    kdu.guard = ManuallyDrop::new(KGuard(901));
    unsafe { print_i32(kdu.guard.0); ManuallyDrop::drop(&mut kdu.guard); }
    kdu.guard = ManuallyDrop::new(KGuard(902));
    unsafe { print_i32(kdu.guard.0); ManuallyDrop::drop(&mut kdu.guard); }
`

  return { body, items, abort: false, usesAlloc: true }
}

// ---------------------------------------------------------------------------- single-tier mode

function singleTierProgram(tier) {
  const a = int(3, 40)
  const b = int(-20, 20) || 7
  switch (tier) {
    case 'rcfree':
      return {
        usesAlloc: true,
        abort: false,
        items: `
use alloc::rc::Rc;
use core::hint::black_box;
struct StNode { a: i32, b: u32 }
#[inline(never)]
fn st_sum(x: Rc<StNode>, y: Rc<StNode>) -> i32 {
    x.a.wrapping_mul(31).wrapping_add(x.b as i32).wrapping_add(y.a * 7).wrapping_add(y.b as i32)
}`,
        body: `    let n1 = Rc::new(StNode { a: black_box(${a}), b: black_box(5u32) });
    let n2 = Rc::clone(&n1);
    print_i32(st_sum(Rc::clone(&n1), n2));
    let n3 = Rc::new(StNode { a: black_box(${b}), b: 9 });
    print_i32(st_sum(n1, n3));`,
      }
    case 'rc_counted':
      return {
        usesAlloc: true,
        abort: false,
        items: `
use alloc::rc::Rc;
use core::hint::black_box;
#[derive(Clone)]
struct StCnt { a: i32, b: u32 }`,
        body: `    let mut r1 = Rc::new_cyclic(|w| StCnt { a: black_box(${a}) + (w.strong_count() as i32), b: 3 });
    let r2 = Rc::clone(&r1);
    let w = Rc::downgrade(&r1);
    print_usize(Rc::strong_count(&r1));
    Rc::make_mut(&mut r1).a = r1.a.wrapping_add(black_box(${b}));
    print_bool(Rc::ptr_eq(&r1, &r2));
    print_i32(r1.a);
    print_i32(w.upgrade().map_or(-1, |u| u.a));
    drop(r2);
    print_bool(w.upgrade().is_none());`,
      }
    case 'nstr':
      return {
        usesAlloc: true,
        abort: false,
        items: `
use alloc::string::String;
use core::hint::black_box;
#[inline(never)]
fn st_str_len(s: &str) -> usize { s.len() + s.chars().count() * 10 }`,
        body: `    let mut s = black_box(String::from("🪐ö:a"));
    let snap = s.clone();
    print_usize(st_str_len(&s));
    s.push_str(":п!");
    print_usize(st_str_len(&s));
    print_usize(st_str_len(&snap));
    print_str(&snap);
    print_str(&s);`,
      }
    case 'soa':
      return {
        usesAlloc: true,
        abort: false,
        items: `
use alloc::vec::Vec;
use core::hint::black_box;
#[derive(Clone, Copy)]
struct StRec { x: i32, y: u32, w: f64, ok: bool }
#[inline(never)]
fn st_step(recs: &mut [StRec], d: i32) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < recs.len() {
        recs[i].x = recs[i].x.wrapping_add(d).wrapping_add(i as i32);
        recs[i].y = recs[i].y.wrapping_add(1);
        recs[i].w += 0.25;
        recs[i].ok = !recs[i].ok;
        acc = acc.wrapping_mul(17).wrapping_add(recs[i].x).wrapping_add(recs[i].y as i32).wrapping_add(recs[i].ok as i32);
        i += 1;
    }
    acc
}`,
        body: `    let mut v: Vec<StRec> = Vec::with_capacity(8);
    for i in 0..black_box(6i32) {
        v.push(StRec { x: i * 3 + ${a}, y: (i as u32) + 1, w: (i as f64) * 0.5, ok: i % 2 == 0 });
    }
    print_i32(st_step(&mut v, black_box(${b})));
    print_i32(st_step(&mut v, black_box(-${b})));
    if let Some(p) = v.pop() { print_i32(p.x); print_f64(p.w); }`,
      }
    case 'null_niche':
      return {
        usesAlloc: true,
        abort: false,
        items: `
use alloc::boxed::Box;
use core::hint::black_box;
struct StBox { id: u32, v: i32 }`,
        body: `    let mut opt: Option<Box<StBox>> = black_box(Some(Box::new(StBox { id: 3, v: ${a} })));
    print_usize(opt.as_slice().len());
    if let Some(p) = opt.as_mut_slice().first_mut() { p.v = p.v.wrapping_add(black_box(${b})); }
    print_i32(opt.as_ref().map_or(-1, |p| p.v));
    let old = opt.take();
    print_usize(opt.as_slice().len());
    print_i32(old.map_or(-2, |p| p.v));`,
      }
    case 'cell_vec':
      return {
        usesAlloc: true,
        abort: false,
        items: `
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::hint::black_box;`,
        body: `    let c: Cell<Vec<i32>> = Cell::new(black_box(vec![${a}, ${b}, 7]));
    let mut v = c.take();
    print_usize(v.len());
    v.push(black_box(19));
    let prev = c.replace(v);
    print_usize(prev.len());
    let v2 = c.take();
    print_i32(v2.iter().copied().fold(0i32, |x, y| x.wrapping_mul(31).wrapping_add(y)));
    c.set(v2);`,
      }
    case 'btree_zst':
      return {
        usesAlloc: true,
        abort: false,
        items: `
use alloc::collections::BTreeMap;
use core::hint::black_box;
use core::mem;`,
        body: `    let mut m: BTreeMap<(), i64> = BTreeMap::new();
    m.insert((), black_box(${a}i64));
    print_i64(m.get(&()).copied().unwrap_or(-1));
    *m.entry(()).or_insert(0) += black_box(${b}i64);
    let taken = mem::take(&mut m);
    print_usize(m.len());
    print_i64(taken.get(&()).copied().unwrap_or(-9));`,
      }
    case 'union_prefix':
    default:
      return {
        usesAlloc: false,
        abort: false,
        items: `
use core::hint::black_box;
#[repr(C)]
#[derive(Clone, Copy)]
struct StH { tag: u32, val: i32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct StO { head: StH, extra: u64 }
#[repr(C)]
#[derive(Clone, Copy)]
union StU { pair: [u32; 2], wide: u64 }`,
        body: `    let mut o = black_box(StO { head: StH { tag: 5, val: ${a} }, extra: 0x10_0000_0001u64 });
    let r1 = unsafe { (&*((&o as *const StO) as *const StH)).val };
    print_i32(r1);
    unsafe {
        let hp = &mut *((&mut o as *mut StO) as *mut StH);
        hp.val = hp.val.wrapping_add(black_box(${b}));
        hp.tag = hp.tag.wrapping_add(3);
    }
    print_u32(o.head.tag);
    print_i32(o.head.val);
    let mut u = StU { pair: [o.head.tag, o.head.val as u32] };
    unsafe { print_u32(u.pair[0]); print_u32(u.pair[1]); }
    u.wide = (((${a}u64) + 1) << 32) | (o.head.tag as u64);
    unsafe { print_u64(u.wide); }`,
      }
  }
}

// ---------------------------------------------------------------------------- assembly

const generators = {
  a: familyA,
  b: familyB,
  c: familyC,
  d: familyD,
  e: familyE,
  f: familyF,
  g: familyG,
  h: familyH,
  i: familyI,
  j: familyJ,
  k: familyK,
}

const activeTier = singleTier ? (tierOpt ?? SINGLE_TIERS[seed % SINGLE_TIERS.length]) : null
const generated = singleTier ? singleTierProgram(activeTier) : generators[family]()

const wasmBumpAllocator = generated.usesAlloc
  ? `
#[cfg(fuzz_wasm_alloc)]
mod __fuzz_wasm_alloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::UnsafeCell;
    use core::ptr;
    use core::sync::atomic::{AtomicUsize, Ordering};

    const HEAP_SIZE: usize = 4 * 1024 * 1024;

    #[repr(align(16))]
    struct Heap(UnsafeCell<[u8; HEAP_SIZE]>);
    unsafe impl Sync for Heap {}

    static HEAP: Heap = Heap(UnsafeCell::new([0; HEAP_SIZE]));
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Bump;

    unsafe impl GlobalAlloc for Bump {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let align = layout.align().max(1);
            let size = layout.size();
            let base = unsafe { (*HEAP.0.get()).as_mut_ptr() as usize };
            let mut cur = NEXT.load(Ordering::Relaxed);
            loop {
                let Some(addr) = base.checked_add(cur) else {
                    return ptr::null_mut();
                };
                let rem = addr & (align - 1);
                let pad = if rem == 0 { 0 } else { align - rem };
                let Some(aligned) = cur.checked_add(pad) else {
                    return ptr::null_mut();
                };
                let end = match aligned.checked_add(size) {
                    Some(e) if e <= HEAP_SIZE => e,
                    _ => return ptr::null_mut(),
                };
                match NEXT.compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return unsafe { (*HEAP.0.get()).as_mut_ptr().add(aligned) },
                    Err(v) => cur = v,
                }
            }
        }

        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
    }

    #[global_allocator]
    static ALLOC: Bump = Bump;
}
`
  : ''

const program = `//! Generated by scripts/fuzz/gen.mjs — seed ${seed}, family ${singleTier ? `st_${activeTier}` : family}. Do not edit by hand.
//!
//! Regenerate with: node scripts/fuzz/gen.mjs ${seed}${singleTier ? ` --single-tier --tier ${activeTier}` : ` --family ${family}`}${includeLargeEnums ? ' --include-large-enums' : ''}
${generated.abort ? '//!\n//! This program is REQUIRED to abort: it ends in a `#[track_caller]` panic.\n' : ''}
#![no_std]
#![no_main]
#![allow(dead_code, unused_variables, unused_mut, clippy::all)]
${generated.crateAttrs ?? ''}${generated.usesAlloc ? '\nextern crate alloc;\n' : ''}
unsafe extern "C" {
    fn js_log_i32(x: i32);
    fn js_log_i64(x: i64);
    fn js_log_f64(x: f64);
    fn js_log_bool(x: bool);
    fn js_log_str(s: &str);
    fn js_abort(msg: &str) -> !;
}

fn print_i32(x: i32) {
    unsafe { js_log_i32(x) }
}

/// Every \`u32\` is exact in a double, and \`js_log_i32\` would print \`u32::MAX\` as \`-1\`.
fn print_u32(x: u32) {
    unsafe { js_log_f64(x as f64) }
}

fn print_usize(x: usize) {
    unsafe { js_log_f64(x as f64) }
}

fn print_i64(x: i64) {
    unsafe { js_log_i64(x) }
}

/// A \`u64\` does not fit a double, so it goes out as the \`i64\` with the same bits.
fn print_u64(x: u64) {
    unsafe { js_log_i64(x as i64) }
}

/// A \`u128\` goes out as its two halves, high first, each as the \`i64\` with the same bits.
fn print_u128(x: u128) {
    print_i64((x >> 64) as u64 as i64);
    print_i64(x as u64 as i64);
}

fn print_i128(x: i128) {
    print_u128(x as u128);
}

fn print_f64(x: f64) {
    unsafe { js_log_f64(x) }
}

fn print_bool(x: bool) {
    unsafe { js_log_bool(x) }
}

fn print_str(s: &str) {
    unsafe { js_log_str(s) }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    if let Some(location) = info.location() {
        print_str(location.file());
        print_i32(location.line() as i32);
    }
    unsafe { js_abort("panic") }
}
${generated.items}
#[unsafe(no_mangle)]
pub fn rust_entry() {
${generated.body}
}
${wasmBumpAllocator}`

process.stdout.write(program)
