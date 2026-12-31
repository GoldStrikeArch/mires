#!/usr/bin/env node
//
// Grammar & type-directed random Rust AST and CFG generator for `mires` differential fuzzing.
//
// Usage:
//   node scripts/fuzz/gen-ast.mjs <seed> [--mode no_std|std] [--max-depth <N>] [--funcs <N>]
//
// Generates structurally novel, defined-behavior safe Rust programs from a randomized type graph,
// function call graph, recursive expression grammar, and structured/labeled CFG generator:
//
//   * Random Type Graph: structs (1-6 fields, nested, Copy and non-Copy with DropGuard), enums
//     (2-12 variants with unit/tuple/struct payloads, negative #[repr(i32)] discriminants, nested
//     Option/Result/NonZero), tuples, fixed arrays, and a non-escaping flat SoaNode for Vec<SoaNode>.
//   * Traits, Generics & Trait Objects: traits with associated types & default methods, generic
//     wrappers & functions with trait bounds + turbofish calls, `&dyn Trait` slices/nested calls,
//     `&mut dyn Trait` stateful loops, and `Box<dyn Trait>` with vtable Drop glue.
//   * Closures & Higher-Order Functions: `Fn`, `FnMut`, `FnOnce` capturing by `&`, `&mut`, and
//     `move`, stored/invoked in loops, generic HOFs, `&mut dyn FnMut`, and closure factories.
//   * Iterator Chains: `.iter()`, `.enumerate()`, `.filter()`, `.map()`, `.zip()`, `.flat_map()`,
//     `.take()`, `.skip()`, `.fold()`, `.rev()`, `.chunks()`, `.windows()`, and `.collect::<Vec<_>>()`.
//   * Formatting (`core::fmt`): custom `Display` + `Debug`, width/fill/align/precision/hex/sign,
//     `write!` into fixed stack `fmt::Write` buffer (`no_std`) and `format!`/`String` (`std`).
//   * Random Call Graph: 3-8 helper functions with value, &T, &mut T, slice, and closure
//     (impl Fn/FnMut/FnOnce) parameters, bounded direct & mutual recursion (fuel counters).
//   * Random Nested Expressions: depth-bounded expression trees across all integer widths
//     (wrapping/checked/saturating ops, shifts, rotates, bit ops, casts), bool (short-circuit
//     &&/||), char, f32/f64, field/tuple/array projections, if/else, and match expressions.
//   * Random Structured + Irreducible-Friendly CFGs: fuel-bounded for/while/loop, labeled
//     `'l: loop` with `break 'l val` / `continue 'l`, nested match with guards, early return,
//     and DropGuard drop-order logging across every exit path.
//   * Richer 64-bit Digest Observation: mixes `i64`/`u64`, canonical `f64::to_bits()`, formatted
//     byte hashes, iterator outputs, and drop-order hashes without hashing raw `usize`/pointers.
//   * Two modes:
//       --mode no_std (default): `#![no_std]` `#![no_main]` + `extern crate alloc` + wasm32 bump
//         allocator, compatible with LLVM wasm32 vs `scripts/compile_core.sh`.
//       --mode std: full `std` crate compatible with native `rustc` vs `compile_core.sh` /
//         `cargo mires`, adding `Rc<RefCell<...>>` + `Weak` graphs, `catch_unwind` panics +
//         deterministic `Rc<RefCell<Vec<u32>>>` drop-during-unwind sentinels, constant-hash
//         collision `HashMap`/`HashSet`, 200+-key `BTreeMap` splits/merges, `PathBuf` +
//         `Cursor`/`BufWriter`, `f32`/`f64` transcendental math, and multi-yield `async` futures.

const argv = process.argv.slice(2)
const seed = Number(argv[0])
if (!Number.isInteger(seed) || seed < 0) {
  console.error('usage: gen-ast.mjs <seed> [--mode no_std|std] [--max-depth <N>] [--funcs <N>] [--single-tier] [--tier <name>]')
  process.exit(2)
}

let mode = 'no_std'
let maxDepthOpt = null
let funcsOpt = null
let singleTier = false
let tierOpt = null

for (let i = 1; i < argv.length; i += 1) {
  if (argv[i] === '--mode') {
    mode = argv[i + 1] ?? ''
    i += 1
  } else if (argv[i] === '--max-depth') {
    maxDepthOpt = Number(argv[i + 1])
    i += 1
  } else if (argv[i] === '--funcs') {
    funcsOpt = Number(argv[i + 1])
    i += 1
  } else if (argv[i] === '--single-tier') {
    singleTier = true
  } else if (argv[i] === '--tier') {
    tierOpt = argv[i + 1] ?? ''
    singleTier = true
    i += 1
  } else {
    console.error(`gen-ast.mjs: unknown option: ${argv[i]}`)
    process.exit(2)
  }
}

if (mode !== 'no_std' && mode !== 'std') {
  console.error(`gen-ast.mjs: --mode must be no_std or std, got: ${mode}`)
  process.exit(2)
}

const SINGLE_TIERS =
  mode === 'std'
    ? ['rcfree', 'rc_counted', 'nstr', 'soa', 'tier1_map', 'null_niche', 'cell_vec', 'union_prefix']
    : ['rcfree', 'rc_counted', 'nstr', 'soa', 'btree_zst', 'null_niche', 'cell_vec', 'union_prefix']
if (tierOpt !== null && !SINGLE_TIERS.includes(tierOpt)) {
  console.error(`gen-ast.mjs: --tier must be one of ${SINGLE_TIERS.join(', ')} (got ${tierOpt})`)
  process.exit(2)
}

const MAX_EXPR_DEPTH =
  Number.isInteger(maxDepthOpt) && maxDepthOpt >= 1 && maxDepthOpt <= 6 ? maxDepthOpt : 3

// Deterministic mulberry32 PRNG (mode-salted so no_std and std explore distinct AST shapes).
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

const modeSalt = mode === 'std' ? 0x9e3779b9 : 0x517cc1b7
const rng = mulberry32((Math.imul(seed + 1, 2654435761) ^ modeSalt) >>> 0)
const int = (min, max) => min + Math.floor(rng() * (max - min + 1))
const pick = (arr) => arr[int(0, arr.length - 1)]
const chance = (p) => rng() < p

// ============================================================================
// 1. Type Representation & Random Type Graph
// ============================================================================

const CORE_MOD = mode === 'std' ? 'std' : 'core'

// In `--mode std`, native host rustc has 64-bit usize/isize while mires has 32-bit usize/isize.
// Exclude isize/usize from arbitrary width-sensitive arithmetic in `std` mode so outputs match 100%.
const INT_TYPES =
  mode === 'std'
    ? ['i8', 'u8', 'i16', 'u16', 'i32', 'u32', 'i64', 'u64', 'i128', 'u128']
    : ['i8', 'u8', 'i16', 'u16', 'i32', 'u32', 'i64', 'u64', 'i128', 'u128', 'isize', 'usize']

const SIGNED_INTS = new Set(['i8', 'i16', 'i32', 'i64', 'i128', 'isize'])
const INT_BITS = {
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

const makePrim = (kind, name) => ({ kind, name, isCopy: true, hasDrop: false })

const T_BOOL = makePrim('bool', 'bool')
const T_CHAR = makePrim('char', 'char')
const T_F32 = makePrim('float', 'f32')
const T_F64 = makePrim('float', 'f64')
const T_INTS = Object.fromEntries(INT_TYPES.map((w) => [w, makePrim('int', w)]))
const T_I32 = T_INTS.i32
const T_U32 = T_INTS.u32

const T_DROP_GUARD = {
  kind: 'drop_guard',
  name: 'DropGuard',
  isCopy: false,
  hasDrop: true,
}

const NONZERO_TYPES = [
  { kind: 'nonzero', name: `${CORE_MOD}::num::NonZeroU8`, inner: T_INTS.u8, isCopy: true, hasDrop: false },
  { kind: 'nonzero', name: `${CORE_MOD}::num::NonZeroU32`, inner: T_INTS.u32, isCopy: true, hasDrop: false },
  { kind: 'nonzero', name: `${CORE_MOD}::num::NonZeroI32`, inner: T_INTS.i32, isCopy: true, hasDrop: false },
  { kind: 'nonzero', name: `${CORE_MOD}::num::NonZeroU64`, inner: T_INTS.u64, isCopy: true, hasDrop: false },
]

function makeOptionType(inner) {
  return {
    kind: 'option',
    name: `Option<${inner.name}>`,
    inner,
    isCopy: inner.isCopy,
    hasDrop: inner.hasDrop,
  }
}

function makeResultType(ok, err) {
  return {
    kind: 'result',
    name: `Result<${ok.name}, ${err.name}>`,
    ok,
    err,
    isCopy: ok.isCopy && err.isCopy,
    hasDrop: ok.hasDrop || err.hasDrop,
  }
}

function makeTupleType(elems) {
  return {
    kind: 'tuple',
    name: `(${elems.map((e) => e.name).join(', ')})`,
    elems,
    isCopy: elems.every((e) => e.isCopy),
    hasDrop: elems.some((e) => e.hasDrop),
  }
}

function makeArrayType(elem, len) {
  return {
    kind: 'array',
    name: `[${elem.name}; ${len}]`,
    elem,
    len,
    isCopy: elem.isCopy,
    hasDrop: elem.hasDrop,
  }
}

const primPool = [
  ...Object.values(T_INTS),
  T_BOOL,
  T_CHAR,
  T_F32,
  T_F64,
  ...NONZERO_TYPES,
]

const copyTypePool = [...primPool]
const allTypePool = [...primPool, T_DROP_GUARD]
const generatedStructs = []
const generatedEnums = []
const typeDefLines = []

// Unique monotonic tag counter for DropGuard instances so every drop prints a distinct ID.
let nextDropTag = 100
const allocDropTag = () => {
  const t = nextDropTag
  nextDropTag += 1
  return t
}

// Helper to digest any expression `expr` (passed as `&expr` when non-Copy or aggregate) into i32.
function digestExpr(ty, valExpr, isRef = false) {
  const v = isRef ? `(*${valExpr})` : `(${valExpr})`
  const refV = isRef ? `(${valExpr})` : `(&(${valExpr}))`
  switch (ty.kind) {
    case 'int': {
      const w = ty.name
      if (w === 'i32') return v
      if (w === 'u32') return `(${v} as i32)`
      if (w === 'i8' || w === 'u8' || w === 'i16' || w === 'u16') return `(${v} as i32)`
      if (w === 'isize' || w === 'usize') return `(${v} as i32)`
      if (w === 'i64' || w === 'u64') return `((${v} as u64) as i32 ^ ((${v} as u64) >> 32) as i32)`
      if (w === 'i128' || w === 'u128') {
        return `(((${v} as u128) as i32) ^ (((${v} as u128) >> 32) as i32) ^ (((${v} as u128) >> 64) as i32) ^ (((${v} as u128) >> 96) as i32))`
      }
      return `(${v} as i32)`
    }
    case 'bool':
      return `(if ${v} { 1i32 } else { 0i32 })`
    case 'char':
      return `((${v} as u32) as i32)`
    case 'float':
      if (ty.name === 'f32') return `(canon_f32_bits(${v}) as i32)`
      return `{ let _b = canon_f64_bits(${v}); (_b as i32) ^ ((_b >> 32) as i32) }`
    case 'nonzero':
      return digestExpr(ty.inner, `${v}.get()`, false)
    case 'drop_guard':
      return `(${refV}.tag)`
    case 'struct':
      return `${ty.digestFn}(${refV})`
    case 'enum':
      return `${ty.digestFn}(${refV})`
    case 'option':
      return `(match ${refV} { Some(_x) => ${digestExpr(ty.inner, '_x', true)}.wrapping_mul(31).wrapping_add(1), None => -17i32 })`
    case 'result':
      return `(match ${refV} { Ok(_x) => ${digestExpr(ty.ok, '_x', true)}.wrapping_mul(17).wrapping_add(3), Err(_e) => ${digestExpr(ty.err, '_e', true)}.wrapping_mul(19).wrapping_sub(5) })`
    case 'tuple': {
      const parts = ty.elems.map((el, idx) => digestExpr(el, `(&${refV}.${idx})`, true))
      return parts.reduce((acc, p) => `(${acc}).wrapping_mul(31).wrapping_add(${p})`)
    }
    case 'array':
      return `{ let mut _ah = 0i32; let _ar = ${refV}; for _ae in _ar.iter() { _ah = _ah.wrapping_mul(31).wrapping_add(${digestExpr(ty.elem, '_ae', true)}); } _ah }`
    default:
      return '0i32'
  }
}

// Helper to digest any expression into a full 64-bit u64 (preserving i64/u64/i128/u128/f64 bits).
function digest64Expr(ty, valExpr, isRef = false) {
  const v = isRef ? `(*${valExpr})` : `(${valExpr})`
  const refV = isRef ? `(${valExpr})` : `(&(${valExpr}))`
  switch (ty.kind) {
    case 'int': {
      const w = ty.name
      if (w === 'u64') return v
      if (w === 'i64') return `(${v} as u64)`
      if (w === 'i8' || w === 'i16' || w === 'i32' || w === 'isize') return `((${v} as i64) as u64)`
      if (w === 'u8' || w === 'u16' || w === 'u32' || w === 'usize') return `(${v} as u64)`
      if (w === 'i128' || w === 'u128') {
        return `mix_u64(((${v} as u128) as u64), (((${v} as u128) >> 64) as u64))`
      }
      return `(${v} as u64)`
    }
    case 'bool':
      return `(if ${v} { 0x9e37_79b9_7f4a_7c15u64 } else { 0x517c_c1b7_2722_0a95u64 })`
    case 'char':
      return `((${v} as u32) as u64)`
    case 'float':
      if (ty.name === 'f32') return `(canon_f32_bits(${v}) as u64)`
      return `canon_f64_bits(${v})`
    case 'nonzero':
      return digest64Expr(ty.inner, `${v}.get()`, false)
    case 'drop_guard':
      return `((${refV}.tag as i64) as u64)`
    case 'struct':
      return `${ty.digest64Fn}(${refV})`
    case 'enum':
      return `${ty.digest64Fn}(${refV})`
    case 'option':
      return `(match ${refV} { Some(_x) => mix_u64(0x1111_2222_3333_4444u64, ${digest64Expr(ty.inner, '_x', true)}), None => 0x5555_6666_7777_8888u64 })`
    case 'result':
      return `(match ${refV} { Ok(_x) => mix_u64(0x1357_9bdf_2468_ace0u64, ${digest64Expr(ty.ok, '_x', true)}), Err(_e) => mix_u64(0xfedc_ba98_7654_3210u64, ${digest64Expr(ty.err, '_e', true)}) })`
    case 'tuple': {
      const parts = ty.elems.map((el, idx) => digest64Expr(el, `(&${refV}.${idx})`, true))
      return parts.reduce((acc, p) => `mix_u64(${acc}, ${p})`)
    }
    case 'array':
      return `{ let mut _ah = 0xcbf2_9ce4_8422_2325u64; let _ar = ${refV}; for _ae in _ar.iter() { _ah = mix_u64(_ah, ${digest64Expr(ty.elem, '_ae', true)}); } _ah }`
    default:
      return '0u64'
  }
}

// --- Generate dedicated non-escaping SoaNode for Vec<SoaNode> ---
const soaScalarChoices = [
  { name: 'f0', ty: T_INTS.i32 },
  { name: 'f1', ty: T_INTS.u32 },
  { name: 'f2', ty: T_F64 },
  { name: 'f3', ty: T_BOOL },
  { name: 'f4', ty: T_INTS.i16 },
  { name: 'f5', ty: T_INTS.u16 },
]
const soaFieldCount = int(2, 6)
const soaFields = soaScalarChoices.slice(0, soaFieldCount)
typeDefLines.push(`#[derive(Clone, Copy)]
struct SoaNode {
${soaFields.map((f) => `    ${f.name}: ${f.ty.name},`).join('\n')}
}

#[inline(never)]
fn soa_node_step(recs: &mut [SoaNode]) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < recs.len() {
        recs[i].f0 = recs[i].f0.wrapping_add((i as i32).wrapping_mul(3));
        recs[i].f1 = recs[i].f1.wrapping_add(1);
        acc = acc.wrapping_mul(17).wrapping_add(recs[i].f0).wrapping_add(recs[i].f1 as i32);
        i += 1;
    }
    acc
}`)

// --- Generate 2..5 random structs (1..6 fields, Copy + non-Copy) ---
const numStructs = int(2, 5)
for (let si = 0; si < numStructs; si += 1) {
  const name = `AstStruct${si}`
  const wantCopy = si === 0 ? true : si === 1 ? false : chance(0.55)
  const fieldCount = int(1, 6)
  const fields = []
  let hasDropGuardField = false
  for (let fi = 0; fi < fieldCount; fi += 1) {
    let fty
    if (!wantCopy && fi === fieldCount - 1 && !hasDropGuardField) {
      fty = T_DROP_GUARD
      hasDropGuardField = true
    } else if (wantCopy) {
      const pool = copyTypePool.filter((t) => t.kind !== 'array' || t.len <= 4)
      fty = chance(0.25) ? makeOptionType(pick(primPool)) : pick(pool)
    } else {
      fty = chance(0.25) ? T_DROP_GUARD : pick(allTypePool)
      if (!fty.isCopy) hasDropGuardField = true
    }
    fields.push({ name: `f${fi}`, ty: fty })
  }
  const isCopy = wantCopy && fields.every((f) => f.ty.isCopy)
  const customDrop = !isCopy && chance(0.5)
  const hasDrop = customDrop || fields.some((f) => f.ty.hasDrop)
  const digestFn = `digest_struct_${si}`
  const digest64Fn = `digest64_struct_${si}`
  const st = { kind: 'struct', name, fields, isCopy, hasDrop, customDrop, digestFn, digest64Fn }

  const deriveAttr = isCopy ? '#[derive(Clone, Copy)]\n' : ''
  typeDefLines.push(`${deriveAttr}struct ${name} {\n${fields.map((f) => `    ${f.name}: ${f.ty.name},`).join('\n')}\n}`)
  if (customDrop) {
    const dropSeedTag = allocDropTag()
    const fieldMix = digestExpr(fields[0].ty, `(&self.${fields[0].name})`, true)
    typeDefLines.push(`impl Drop for ${name} {\n    fn drop(&mut self) {\n        log_drop(${dropSeedTag}i32.wrapping_add(${fieldMix} & 15));\n    }\n}`)
  }
  const bodyAcc = fields
    .map((f) => `    _acc = _acc.wrapping_mul(37).wrapping_add(${digestExpr(f.ty, `(&v.${f.name})`, true)});`)
    .join('\n')
  typeDefLines.push(`#[forbid(unsafe_code)]\n#[inline(never)]\nfn ${digestFn}(v: &${name}) -> i32 {\n    let mut _acc = ${(si + 1) * 17}i32;\n${bodyAcc}\n    _acc\n}`)
  const bodyAcc64 = fields
    .map((f) => `    _acc = mix_u64(_acc, ${digest64Expr(f.ty, `(&v.${f.name})`, true)});`)
    .join('\n')
  typeDefLines.push(`#[forbid(unsafe_code)]\n#[inline(never)]\nfn ${digest64Fn}(v: &${name}) -> u64 {\n    let mut _acc = ${((si + 1) * 0x10101) >>> 0}u64 ^ 0xcbf2_9ce4_8422_2325u64;\n${bodyAcc64}\n    _acc\n}`)

  generatedStructs.push(st)
  allTypePool.push(st)
  if (isCopy) copyTypePool.push(st)
}

// --- Generate 1 fieldless #[repr(i32)] enum with negative discriminants ---
{
  const name = 'AstSignedTag'
  const discrs = [-1000, -17, -1, 0, 1, 7, 42]
  const count = int(3, discrs.length)
  const chosen = discrs.slice(0, count)
  const variants = chosen.map((d, idx) => ({ name: `T${idx}`, kind: 'unit', discr: d, fields: [] }))
  const digestFn = 'digest_signed_tag'
  const digest64Fn = 'digest64_signed_tag'
  const en = { kind: 'enum', name, variants, isCopy: true, hasDrop: false, isReprI32: true, digestFn, digest64Fn }
  typeDefLines.push(
    `#[repr(i32)]\n#[derive(Clone, Copy, PartialEq)]\nenum ${name} {\n${variants.map((v) => `    ${v.name} = ${v.discr},`).join('\n')}\n}`
  )
  typeDefLines.push(`#[forbid(unsafe_code)]\n#[inline(never)]\nfn ${digestFn}(v: &${name}) -> i32 {\n    (*v as i32).wrapping_mul(3).wrapping_add(1)\n}`)
  typeDefLines.push(`#[forbid(unsafe_code)]\n#[inline(never)]\nfn ${digest64Fn}(v: &${name}) -> u64 {\n    mix_u64(0x243f_6a88_85a3_08d3u64, ((*v as i32) as i64) as u64)\n}`)
  generatedEnums.push(en)
  copyTypePool.push(en)
  allTypePool.push(en)
}

// --- Generate 2..4 random payload enums (2..12 variants, unit/tuple/struct payloads, Copy & Drop) ---
const numEnums = int(2, 4)
for (let ei = 0; ei < numEnums; ei += 1) {
  const name = `AstEnum${ei}`
  const wantCopy = ei === 0 ? true : ei === 1 ? false : chance(0.5)
  const variantCount = ei === 0 ? int(2, 6) : ei === 1 ? int(3, 8) : int(5, 12)
  const variants = []
  let usedNonCopy = false
  for (let vi = 0; vi < variantCount; vi += 1) {
    const vname = `V${vi}`
    const shapeRoll = rng()
    if (vi === 0 && chance(0.4)) {
      variants.push({ name: vname, kind: 'unit', fields: [] })
    } else if (shapeRoll < 0.25) {
      variants.push({ name: vname, kind: 'unit', fields: [] })
    } else if (shapeRoll < 0.65) {
      const arity = int(1, 2)
      const fields = []
      for (let k = 0; k < arity; k += 1) {
        let fty
        if (!wantCopy && !usedNonCopy && vi === variantCount - 1 && k === 0) {
          fty = T_DROP_GUARD
          usedNonCopy = true
        } else {
          fty = wantCopy ? pick(copyTypePool) : pick(allTypePool)
          if (!fty.isCopy) usedNonCopy = true
        }
        fields.push({ name: `_${k}`, ty: fty })
      }
      variants.push({ name: vname, kind: 'tuple', fields })
    } else {
      const arity = int(1, 3)
      const fields = []
      for (let k = 0; k < arity; k += 1) {
        let fty
        if (!wantCopy && !usedNonCopy && vi === variantCount - 1 && k === 0) {
          fty = T_DROP_GUARD
          usedNonCopy = true
        } else {
          fty = wantCopy ? pick(copyTypePool) : pick(allTypePool)
          if (!fty.isCopy) usedNonCopy = true
        }
        fields.push({ name: `p${k}`, ty: fty })
      }
      variants.push({ name: vname, kind: 'struct', fields })
    }
  }
  const isCopy = wantCopy && variants.every((v) => v.fields.every((f) => f.ty.isCopy))
  const hasDrop = variants.some((v) => v.fields.some((f) => f.ty.hasDrop))
  const digestFn = `digest_enum_${ei}`
  const digest64Fn = `digest64_enum_${ei}`
  const en = { kind: 'enum', name, variants, isCopy, hasDrop, isReprI32: false, digestFn, digest64Fn }

  const deriveAttr = isCopy ? '#[derive(Clone, Copy)]\n' : ''
  const vLines = variants.map((v) => {
    if (v.kind === 'unit') return `    ${v.name},`
    if (v.kind === 'tuple') return `    ${v.name}(${v.fields.map((f) => f.ty.name).join(', ')}),`
    return `    ${v.name} { ${v.fields.map((f) => `${f.name}: ${f.ty.name}`).join(', ')} },`
  })
  typeDefLines.push(`${deriveAttr}enum ${name} {\n${vLines.join('\n')}\n}`)

  const arms = variants.map((v, idx) => {
    const base = `${(idx + 1) * 13}i32`
    if (v.kind === 'unit') return `        ${name}::${v.name} => ${base},`
    if (v.kind === 'tuple') {
      const binds = v.fields.map((_, k) => `t${k}`)
      const expr = v.fields.reduce(
        (acc, f, k) => `(${acc}).wrapping_mul(31).wrapping_add(${digestExpr(f.ty, binds[k], true)})`,
        base
      )
      return `        ${name}::${v.name}(${binds.join(', ')}) => ${expr},`
    }
    const binds = v.fields.map((f) => f.name)
    const expr = v.fields.reduce(
      (acc, f) => `(${acc}).wrapping_mul(31).wrapping_add(${digestExpr(f.ty, f.name, true)})`,
      base
    )
    return `        ${name}::${v.name} { ${binds.join(', ')} } => ${expr},`
  })
  typeDefLines.push(`#[forbid(unsafe_code)]\n#[inline(never)]\nfn ${digestFn}(v: &${name}) -> i32 {\n    match v {\n${arms.join('\n')}\n    }\n}`)

  const arms64 = variants.map((v, idx) => {
    const base = `0x${(((ei + 1) * 1009 + (idx + 1) * 17) >>> 0).toString(16)}u64`
    if (v.kind === 'unit') return `        ${name}::${v.name} => ${base},`
    if (v.kind === 'tuple') {
      const binds = v.fields.map((_, k) => `t${k}`)
      const expr = v.fields.reduce(
        (acc, f, k) => `mix_u64(${acc}, ${digest64Expr(f.ty, binds[k], true)})`,
        base
      )
      return `        ${name}::${v.name}(${binds.join(', ')}) => ${expr},`
    }
    const binds = v.fields.map((f) => f.name)
    const expr = v.fields.reduce(
      (acc, f) => `mix_u64(${acc}, ${digest64Expr(f.ty, f.name, true)})`,
      base
    )
    return `        ${name}::${v.name} { ${binds.join(', ')} } => ${expr},`
  })
  typeDefLines.push(`#[forbid(unsafe_code)]\n#[inline(never)]\nfn ${digest64Fn}(v: &${name}) -> u64 {\n    match v {\n${arms64.join('\n')}\n    }\n}`)

  generatedEnums.push(en)
  allTypePool.push(en)
  if (isCopy) copyTypePool.push(en)
}

// --- Add nested Option, Option<Option<T>>, Result, Tuples, and Fixed Arrays ---
const extraCompoundTypes = [
  makeOptionType(T_I32),
  makeOptionType(makeOptionType(T_I32)),
  makeOptionType(pick(NONZERO_TYPES)),
  makeOptionType(generatedStructs[0]),
  makeResultType(T_I32, generatedEnums[0]),
  makeResultType(generatedStructs[0], T_U32),
  makeTupleType([pick(copyTypePool), pick(copyTypePool)]),
  makeTupleType([T_I32, pick(copyTypePool), T_BOOL]),
  makeArrayType(pick([T_I32, T_U32, T_INTS.i16, T_INTS.u8, T_BOOL]), int(2, 5)),
  makeArrayType(generatedStructs[0], int(2, 4)),
]
for (const ct of extraCompoundTypes) {
  allTypePool.push(ct)
  if (ct.isCopy) copyTypePool.push(ct)
}
if (generatedStructs.length > 1) {
  allTypePool.push(makeOptionType(generatedStructs[1]))
  allTypePool.push(makeTupleType([generatedStructs[1], T_I32]))
}

// ============================================================================
// 2. Scope & Ownership Environment
// ============================================================================

class Scope {
  constructor(parent = null, loopDepth = 0) {
    this.parent = parent
    this.loopDepth = loopDepth
    this.vars = []
  }

  add(name, ty, opts = {}) {
    const entry = {
      name,
      ty,
      isMut: Boolean(opts.isMut),
      moved: false,
      isRef: Boolean(opts.isRef),
      refMut: Boolean(opts.refMut),
      loopDepth: this.loopDepth,
    }
    this.vars.push(entry)
    return entry
  }

  allEntries() {
    const out = []
    let cur = this
    while (cur) {
      for (let i = cur.vars.length - 1; i >= 0; i -= 1) out.push(cur.vars[i])
      cur = cur.parent
    }
    return out
  }

  findReadable(pred) {
    return this.allEntries().filter((v) => !v.moved && pred(v))
  }

  snapshotMoved() {
    const m = new Map()
    for (const v of this.allEntries()) m.set(v, v.moved)
    return m
  }

  restoreMoved(snap) {
    for (const [v, moved] of snap.entries()) v.moved = moved
  }

  mergeMoved(snaps) {
    for (const snap of snaps) {
      for (const [v, moved] of snap.entries()) {
        if (moved) v.moved = true
      }
    }
  }
}

// ============================================================================
// 3. Literal & Recursive Expression Grammar
// ============================================================================

function intLiteral(w) {
  const tables = {
    i8: ['0', '1', '-1', '2', '-7', '63', '127', '-128', 'i8::MIN', 'i8::MAX', String(int(-120, 120))],
    u8: ['0', '1', '2', '7', '127', '128', '255', 'u8::MAX', String(int(0, 255))],
    i16: ['0', '1', '-1', '13', '-256', '32767', '-32768', 'i16::MIN', 'i16::MAX', String(int(-20000, 20000))],
    u16: ['0', '1', '255', '32768', '65535', 'u16::MAX', String(int(0, 65535))],
    i32: ['0', '1', '-1', '7', '-31', '65535', 'i32::MIN', 'i32::MAX', String(int(-5000, 5000))],
    u32: ['0', '1', '255', '2147483648', '4294967295', 'u32::MAX', String(int(0, 50000))],
    i64: ['0', '1', '-1', '9007199254740993', '-9007199254740993', 'i64::MIN', 'i64::MAX', String(int(-100000, 100000))],
    u64: ['0', '1', '9007199254740993', '18446744073709551615', 'u64::MAX', String(int(0, 100000))],
    i128: ['0', '1', '-1', '18446744073709551617', '-18446744073709551617', 'i128::MIN', 'i128::MAX', String(int(-50000, 50000))],
    u128: ['0', '1', '18446744073709551617', 'u128::MAX', String(int(0, 50000))],
    isize: ['0', '1', '-1', '255', '-256', 'isize::MIN', 'isize::MAX', String(int(-4000, 4000))],
    usize: ['0', '1', '255', '65535', 'usize::MAX', String(int(0, 20000))],
  }
  const raw = pick(tables[w])
  if (/^[a-z]/.test(raw)) return raw
  const suf = `${raw}${w}`
  return raw.startsWith('-') ? `(${suf})` : suf
}

function floatLiteral(w) {
  const vals = [
    `0.0${w}`,
    `(-0.0${w})`,
    `1.0${w}`,
    `(-1.5${w})`,
    `2.25${w}`,
    `(-3.75${w})`,
    `0.125${w}`,
    `${int(-40, 40)}.5${w}`,
    `${w}::INFINITY`,
    `${w}::NEG_INFINITY`,
  ]
  return pick(vals)
}

function charLiteral() {
  return pick(["'a'", "'Z'", "'0'", "'\\n'", "'é'", "'λ'", "'中'", "'🦀'", "'🚀'"])
}

// Helper functions registry populated during Call Graph generation.
const helperFuncs = []

function genExpr(ty, scope, depth, ctx) {
  const canRecurse = depth > 0
  const isExcluded = (v) => Boolean(ctx.excludedVars && ctx.excludedVars.has(v.name))

  // 1. Try reusing an in-scope variable of matching type (or field projection!).
  if (chance(0.45)) {
    const exact = scope.findReadable((v) => !isExcluded(v) && v.ty.name === ty.name)
    if (exact.length > 0) {
      const chosen = pick(exact)
      if (chosen.ty.isCopy) {
        return chosen.isRef ? `(*${chosen.name})` : chosen.name
      }
      if (!chosen.isRef && chosen.loopDepth === scope.loopDepth && !ctx.inShortCircuit) {
        chosen.moved = true
        return chosen.name
      }
    }
    // Try struct field or tuple element projection for Copy target types.
    if (ty.isCopy) {
      const structHolders = scope.findReadable(
        (v) => !isExcluded(v) && v.ty.kind === 'struct' && v.ty.fields.some((f) => f.ty.name === ty.name)
      )
      if (structHolders.length > 0 && chance(0.5)) {
        const h = pick(structHolders)
        const f = pick(h.ty.fields.filter((fld) => fld.ty.name === ty.name))
        return `(${h.name}.${f.name})`
      }
      const tupHolders = scope.findReadable(
        (v) => !isExcluded(v) && v.ty.kind === 'tuple' && v.ty.elems.some((el) => el.name === ty.name)
      )
      if (tupHolders.length > 0 && chance(0.5)) {
        const h = pick(tupHolders)
        const idxs = h.ty.elems.map((el, i) => (el.name === ty.name ? i : -1)).filter((i) => i >= 0)
        return `(${h.name}.${pick(idxs)})`
      }
      const arrHolders = scope.findReadable((v) => !isExcluded(v) && v.ty.kind === 'array' && v.ty.elem.name === ty.name)
      if (arrHolders.length > 0 && chance(0.5)) {
        const h = pick(arrHolders)
        return `(${h.name}[${int(0, h.ty.len - 1)}])`
      }
    }
  }

  // 2. Occasionally emit an `if cond { a } else { b }` expression.
  if (canRecurse && chance(0.14)) {
    const cond = genExpr(T_BOOL, scope, depth - 1, ctx)
    const snap = scope.snapshotMoved()
    const thenE = genExpr(ty, scope, depth - 1, ctx)
    const snapThen = scope.snapshotMoved()
    scope.restoreMoved(snap)
    const elseE = genExpr(ty, scope, depth - 1, ctx)
    const snapElse = scope.snapshotMoved()
    scope.restoreMoved(snap)
    scope.mergeMoved([snapThen, snapElse])
    return `(if ${cond} { ${thenE} } else { ${elseE} })`
  }

  // 3. Occasionally emit a `match` expression on an in-scope enum or Option.
  if (canRecurse && chance(0.12)) {
    const enumVars = scope.findReadable((v) => !isExcluded(v) && v.ty.kind === 'enum')
    if (enumVars.length > 0) {
      const ev = pick(enumVars)
      const refPrefix = ev.isRef ? `(&*${ev.name})` : `(&${ev.name})`
      const mCtx = { ...ctx, excludedVars: new Set([...(ctx.excludedVars ?? []), ev.name]) }
      const snap = scope.snapshotMoved()
      const armSnaps = []
      const arms = []
      const maxArms = Math.min(ev.ty.variants.length, 3)
      for (let i = 0; i < maxArms; i += 1) {
        scope.restoreMoved(snap)
        const v = ev.ty.variants[i]
        const pat =
          v.kind === 'unit'
            ? `${ev.ty.name}::${v.name}`
            : v.kind === 'tuple'
              ? `${ev.ty.name}::${v.name}(..)`
              : `${ev.ty.name}::${v.name} { .. }`
        const body = genExpr(ty, scope, depth - 1, mCtx)
        armSnaps.push(scope.snapshotMoved())
        arms.push(`${pat} => ${body}`)
      }
      if (maxArms < ev.ty.variants.length) {
        scope.restoreMoved(snap)
        const fallback = genExpr(ty, scope, depth - 1, mCtx)
        armSnaps.push(scope.snapshotMoved())
        arms.push(`_ => ${fallback}`)
      }
      scope.restoreMoved(snap)
      scope.mergeMoved(armSnaps)
      return `(match ${refPrefix} { ${arms.join(', ')} })`
    }
  }

  // 4. Occasionally call an eligible earlier helper function returning `ty`.
  if (canRecurse && !ctx.inShortCircuit && ctx.allowedHelpers && ctx.allowedHelpers.length > 0 && chance(0.16)) {
    const matching = ctx.allowedHelpers.filter((hf) => hf.retTy.name === ty.name && !hf.hasClosureParam && !hf.hasSliceParam)
    if (matching.length > 0) {
      const hf = pick(matching)
      const callStr = tryBuildHelperCall(hf, scope, depth - 1, ctx)
      if (callStr) return callStr
    }
  }

  // 5. Type-directed synthesis by `ty.kind`.
  switch (ty.kind) {
    case 'int':
      return genIntExpr(ty, scope, depth, ctx)
    case 'bool':
      return genBoolExpr(scope, depth, ctx)
    case 'char':
      return genCharExpr(scope, depth, ctx)
    case 'float':
      return genFloatExpr(ty, scope, depth, ctx)
    case 'nonzero': {
      const raw = genExpr(ty.inner, scope, Math.max(0, depth - 1), ctx)
      return `(${ty.name}::new((${raw}) | 1${ty.inner.name}).unwrap())`
    }
    case 'drop_guard':
      return `DropGuard { tag: ${allocDropTag()}i32 }`
    case 'struct': {
      const fieldInits = ty.fields.map((f) => `${f.name}: ${genExpr(f.ty, scope, Math.max(0, depth - 1), ctx)}`)
      return `${ty.name} { ${fieldInits.join(', ')} }`
    }
    case 'enum': {
      const v = pick(ty.variants)
      if (v.kind === 'unit') return `${ty.name}::${v.name}`
      if (v.kind === 'tuple') {
        const args = v.fields.map((f) => genExpr(f.ty, scope, Math.max(0, depth - 1), ctx))
        return `${ty.name}::${v.name}(${args.join(', ')})`
      }
      const flds = v.fields.map((f) => `${f.name}: ${genExpr(f.ty, scope, Math.max(0, depth - 1), ctx)}`)
      return `${ty.name}::${v.name} { ${flds.join(', ')} }`
    }
    case 'option':
      if (chance(0.35)) return `Option::<${ty.inner.name}>::None`
      return `Option::<${ty.inner.name}>::Some(${genExpr(ty.inner, scope, Math.max(0, depth - 1), ctx)})`
    case 'result':
      if (chance(0.55)) {
        return `Result::<${ty.ok.name}, ${ty.err.name}>::Ok(${genExpr(ty.ok, scope, Math.max(0, depth - 1), ctx)})`
      }
      return `Result::<${ty.ok.name}, ${ty.err.name}>::Err(${genExpr(ty.err, scope, Math.max(0, depth - 1), ctx)})`
    case 'tuple': {
      const items = ty.elems.map((el) => genExpr(el, scope, Math.max(0, depth - 1), ctx))
      return `(${items.join(', ')})`
    }
    case 'array': {
      const items = Array.from({ length: ty.len }, () => genExpr(ty.elem, scope, Math.max(0, depth - 1), ctx))
      return `[${items.join(', ')}]`
    }
    default:
      return '0i32'
  }
}

function genIntExpr(ty, scope, depth, ctx) {
  const w = ty.name
  if (depth <= 0 || chance(0.28)) return intLiteral(w)

  const opRoll = int(0, 12)
  switch (opRoll) {
    case 0:
    case 1:
    case 2: {
      const op = pick(['wrapping_add', 'wrapping_sub', 'wrapping_mul', 'saturating_add', 'saturating_sub', 'saturating_mul'])
      const a = genExpr(ty, scope, depth - 1, ctx)
      const b = genExpr(ty, scope, depth - 1, ctx)
      return `(${a}).${op}(${b})`
    }
    case 3: {
      const op = pick(['^', '&', '|'])
      const a = genExpr(ty, scope, depth - 1, ctx)
      const b = genExpr(ty, scope, depth - 1, ctx)
      return `((${a}) ${op} (${b}))`
    }
    case 4: {
      const op = pick(['wrapping_shl', 'wrapping_shr', 'rotate_left', 'rotate_right'])
      const a = genExpr(ty, scope, depth - 1, ctx)
      const sh = int(0, INT_BITS[w] + 7)
      return `(${a}).${op}(${sh}u32)`
    }
    case 5: {
      const op = pick(['checked_div', 'checked_rem', 'checked_add', 'checked_sub'])
      const a = genExpr(ty, scope, depth - 1, ctx)
      const b = genExpr(ty, scope, depth - 1, ctx)
      const fb = intLiteral(w)
      return `(${a}).${op}(${b}).unwrap_or(${fb})`
    }
    case 6: {
      const a = genExpr(ty, scope, depth - 1, ctx)
      const unary = SIGNED_INTS.has(w)
        ? pick(['wrapping_neg', 'swap_bytes', 'reverse_bits'])
        : pick(['swap_bytes', 'reverse_bits'])
      return `(${a}).${unary}()`
    }
    case 7: {
      const a = genExpr(ty, scope, depth - 1, ctx)
      const cnt = pick(['count_ones', 'leading_zeros', 'trailing_zeros'])
      return `((${a}).${cnt}() as ${w})`
    }
    case 8: {
      // Cross-width integer cast
      const srcW = pick(INT_TYPES)
      const a = genExpr(T_INTS[srcW], scope, depth - 1, ctx)
      return `((${a}) as ${w})`
    }
    case 9: {
      // Float-to-int saturating cast (always defined in Rust)
      const fTy = pick([T_F32, T_F64])
      const fExpr = genExpr(fTy, scope, depth - 1, ctx)
      return `((${fExpr}) as ${w})`
    }
    case 10: {
      // Bool or char cast to integer
      if (chance(0.5)) {
        const b = genExpr(T_BOOL, scope, depth - 1, ctx)
        return `((if ${b} { 1u32 } else { 0u32 }) as ${w})`
      }
      const c = genExpr(T_CHAR, scope, depth - 1, ctx)
      return `(((${c}) as u32) as ${w})`
    }
    case 11: {
      // Digest an arbitrary in-scope aggregate (exercises non-Copy borrowing without moving!)
      const aggs = scope.findReadable(
        (v) => !(ctx.excludedVars && ctx.excludedVars.has(v.name)) && (v.ty.kind === 'struct' || v.ty.kind === 'enum')
      )
      if (aggs.length > 0) {
        const a = pick(aggs)
        return `((${digestExpr(a.ty, a.name, a.isRef)}) as ${w})`
      }
      return `(!(${genExpr(ty, scope, depth - 1, ctx)}))`
    }
    default: {
      const a = genExpr(ty, scope, depth - 1, ctx)
      const b = genExpr(ty, scope, depth - 1, ctx)
      return `(${a}).overflowing_add(${b}).0`
    }
  }
}

function genBoolExpr(scope, depth, ctx) {
  if (depth <= 0 || chance(0.25)) return pick(['true', 'false'])
  const roll = int(0, 6)
  switch (roll) {
    case 0:
    case 1: {
      const w = pick(INT_TYPES)
      const cmp = pick(['==', '!=', '<', '<=', '>', '>='])
      const a = genExpr(T_INTS[w], scope, depth - 1, ctx)
      const b = genExpr(T_INTS[w], scope, depth - 1, ctx)
      return `((${a}) ${cmp} (${b}))`
    }
    case 2: {
      // Short-circuit && / || (disable moving non-Copy values in RHS!)
      const op = pick(['&&', '||'])
      const lhs = genExpr(T_BOOL, scope, depth - 1, ctx)
      const rhs = genExpr(T_BOOL, scope, depth - 1, { ...ctx, inShortCircuit: true })
      return `((${lhs}) ${op} (${rhs}))`
    }
    case 3:
      return `(!(${genExpr(T_BOOL, scope, depth - 1, ctx)}))`
    case 4: {
      const fTy = pick([T_F32, T_F64])
      const f = genExpr(fTy, scope, depth - 1, ctx)
      const m = pick(['is_sign_negative', 'is_sign_positive', 'is_finite', 'is_nan'])
      return `(${f}).${m}()`
    }
    case 5: {
      const optVars = scope.findReadable(
        (v) => !(ctx.excludedVars && ctx.excludedVars.has(v.name)) && v.ty.kind === 'option'
      )
      if (optVars.length > 0) {
        const ov = pick(optVars)
        const ref = ov.isRef ? ov.name : `(&${ov.name})`
        return `(${ref}.${pick(['is_some', 'is_none'])}())`
      }
      const c1 = genExpr(T_CHAR, scope, depth - 1, ctx)
      const c2 = genExpr(T_CHAR, scope, depth - 1, ctx)
      return `((${c1}) <= (${c2}))`
    }
    default: {
      const fTy = pick([T_F32, T_F64])
      const cmp = pick(['==', '!=', '<', '<=', '>', '>='])
      const a = genExpr(fTy, scope, depth - 1, ctx)
      const b = genExpr(fTy, scope, depth - 1, ctx)
      return `((${a}) ${cmp} (${b}))`
    }
  }
}

function genCharExpr(scope, depth, ctx) {
  if (depth <= 0 || chance(0.65)) return charLiteral()
  const n = genExpr(T_U32, scope, depth - 1, ctx)
  return `(${CORE_MOD}::char::from_u32(65u32 + ((${n}) % 26u32)).unwrap_or('?'))`
}

function genFloatExpr(ty, scope, depth, ctx) {
  const w = ty.name
  if (depth <= 0 || chance(0.35)) return floatLiteral(w)
  const roll = int(0, 5)
  switch (roll) {
    case 0: {
      const op = pick(['+', '-', '*'])
      const a = genExpr(ty, scope, depth - 1, ctx)
      const b = genExpr(ty, scope, depth - 1, ctx)
      return `((${a}) ${op} (${b}))`
    }
    case 1: {
      // Division by non-zero finite constant to avoid NaN/Inf noise while testing float div
      const a = genExpr(ty, scope, depth - 1, ctx)
      const denom = pick([`2.0${w}`, `(-4.0${w})`, `0.5${w}`, `8.0${w}`])
      return `((${a}) / ${denom})`
    }
    case 2: {
      const a = genExpr(ty, scope, depth - 1, ctx)
      const b = genExpr(ty, scope, depth - 1, ctx)
      return `(${a}).copysign(${b})`
    }
    case 3: {
      const a = genExpr(ty, scope, depth - 1, ctx)
      return `(${a}).abs()`
    }
    case 4: {
      // Integer-to-float cast
      const srcW = pick(['i8', 'u8', 'i16', 'u16', 'i32', 'u32'])
      const iv = genExpr(T_INTS[srcW], scope, depth - 1, ctx)
      return `((${iv}) as ${w})`
    }
    default: {
      // Safe min/max (guard against -0.0/+0.0 tie ambiguity!)
      const a = genExpr(ty, scope, depth - 1, ctx)
      const b = genExpr(ty, scope, depth - 1, ctx)
      const fn = pick(['min', 'max'])
      return `{ let _fa = ${a}; let _fb = ${b}; if _fa == 0.0${w} && _fb == 0.0${w} { 0.0${w} } else { _fa.${fn}(_fb) } }`
    }
  }
}

// ============================================================================
// 4. Random Structured + Irreducible-Friendly CFG Generator
// ============================================================================

let nextVarId = 0
const freshVar = (prefix = 'v') => `${prefix}${nextVarId++}`
let nextLabelId = 0
const freshLabel = () => `'l${nextLabelId++}`

function tryBuildHelperCall(hf, scope, depth, ctx) {
  const mutBorrowed = new Set(ctx.excludedVars ? Array.from(ctx.excludedVars) : [])
  const chosenMut = new Map()
  // Pre-reserve all &mut / &mut [T] targets first so no other arg expression aliases them.
  for (let idx = 0; idx < hf.params.length; idx += 1) {
    const p = hf.params[idx]
    if (p.mode === 'mut_ref') {
      const cands = scope.findReadable(
        (v) => v.ty.name === p.ty.name && !mutBorrowed.has(v.name) && (v.isMut || (v.isRef && v.refMut))
      )
      if (cands.length === 0) return null
      const c = pick(cands)
      mutBorrowed.add(c.name)
      chosenMut.set(idx, c)
    } else if (p.mode === 'mut_slice') {
      const cands = scope.findReadable(
        (v) => v.ty.kind === 'array' && v.ty.elem.name === p.elemTy.name && v.isMut && !mutBorrowed.has(v.name)
      )
      if (cands.length === 0) return null
      const c = pick(cands)
      mutBorrowed.add(c.name)
      chosenMut.set(idx, c)
    }
  }
  const argCtx = { ...ctx, excludedVars: mutBorrowed }
  const args = []
  for (let idx = 0; idx < hf.params.length; idx += 1) {
    const p = hf.params[idx]
    if (p.mode === 'fuel_const' || p.isFuel) {
      args.push(`${int(1, 3)}u32`)
    } else if (p.mode === 'val') {
      args.push(genExpr(p.ty, scope, depth, argCtx))
    } else if (p.mode === 'ref') {
      const cands = scope.findReadable((v) => !mutBorrowed.has(v.name) && v.ty.name === p.ty.name)
      if (cands.length > 0) {
        const c = pick(cands)
        args.push(c.isRef ? `(&*${c.name})` : `(&${c.name})`)
      } else {
        args.push(`(&(${genExpr(p.ty, scope, depth, argCtx)}))`)
      }
    } else if (p.mode === 'mut_ref') {
      const c = chosenMut.get(idx)
      args.push(c.isRef ? `(&mut *${c.name})` : `(&mut ${c.name})`)
    } else if (p.mode === 'slice') {
      const cands = scope.findReadable((v) => !mutBorrowed.has(v.name) && v.ty.kind === 'array' && v.ty.elem.name === p.elemTy.name)
      if (cands.length > 0) {
        const c = pick(cands)
        args.push(`(&${c.name}[..])`)
      } else {
        args.push(`(&[${int(-30, 30)}i32, ${int(-30, 30)}i32, ${int(-30, 30)}i32])`)
      }
    } else if (p.mode === 'mut_slice') {
      const c = chosenMut.get(idx)
      args.push(`(&mut ${c.name}[..])`)
    } else if (p.mode === 'fn' || p.mode === 'fn_mut' || p.mode === 'fn_once') {
      const cap = int(-50, 50)
      if (p.mode === 'fn') {
        args.push(`|_cx: i32| _cx.wrapping_mul(3).wrapping_add(${cap}i32)`)
      } else if (p.mode === 'fn_mut') {
        args.push(`{ let mut _st = ${cap}i32; move |_cx: i32| { _st = _st.wrapping_add(_cx); _st } }`)
      } else {
        args.push(`{ let _dg = DropGuard { tag: ${allocDropTag()}i32 }; move |_cx: i32| _cx.wrapping_add(_dg.tag) }`)
      }
    }
  }
  return `${hf.name}(${args.join(', ')})`
}

function genStatements(out, scope, indent, depth, cfgCtx) {
  const pad = ' '.repeat(indent)
  const stmtCount = depth >= 2 ? int(2, 4) : int(1, 3)

  // Always drop-guard some blocks so drop order across early break/continue/return/match is exercised!
  if (chance(0.55)) {
    const dg = freshVar('dg')
    out.push(`${pad}let ${dg} = DropGuard { tag: ${allocDropTag()}i32 };`)
    scope.add(dg, T_DROP_GUARD, { isMut: false })
  }

  for (let s = 0; s < stmtCount; s += 1) {
    const roll = rng()

    // A. Local variable declaration
    if (roll < 0.28 || depth <= 0) {
      const vn = freshVar('v')
      const ty = chance(0.65) ? pick(copyTypePool) : pick(allTypePool)
      const isMut = chance(0.65)
      const init = genExpr(ty, scope, Math.min(MAX_EXPR_DEPTH, depth + 1), cfgCtx)
      out.push(`${pad}let ${isMut ? 'mut ' : ''}${vn}: ${ty.name} = ${init};`)
      scope.add(vn, ty, { isMut })
      continue
    }

    // B. Mutation / mem::swap / mem::replace / field write / array write
    if (roll < 0.48) {
      const muts = scope.findReadable(
        (v) => !(cfgCtx.excludedVars && cfgCtx.excludedVars.has(v.name)) && (v.isMut || (v.isRef && v.refMut))
      )
      if (muts.length > 0) {
        const target = pick(muts)
        const lhs = target.isRef ? `(*${target.name})` : target.name
        const mutCtx = { ...cfgCtx, excludedVars: new Set([...(cfgCtx.excludedVars ?? []), target.name]) }
        if (target.ty.kind === 'struct' && chance(0.55)) {
          const fld = pick(target.ty.fields)
          const rhs = genExpr(fld.ty, scope, Math.min(2, depth), mutCtx)
          out.push(`${pad}${target.name}.${fld.name} = ${rhs};`)
        } else if (target.ty.kind === 'array' && chance(0.65)) {
          const idx = int(0, target.ty.len - 1)
          const rhs = genExpr(target.ty.elem, scope, Math.min(2, depth), mutCtx)
          out.push(`${pad}${lhs}[${idx}] = ${rhs};`)
        } else {
          // Check if we can mem::swap with another distinct mutable of the same type
          const partner = muts.find((m) => m.name !== target.name && m.ty.name === target.ty.name)
          if (partner && chance(0.35)) {
            const pRef = partner.isRef ? partner.name : `&mut ${partner.name}`
            const tRef = target.isRef ? target.name : `&mut ${target.name}`
            out.push(`${pad}${CORE_MOD}::mem::swap(${tRef}, ${pRef});`)
          } else if (chance(0.35) && !target.ty.isCopy) {
            const tRef = target.isRef ? target.name : `&mut ${target.name}`
            const newV = genExpr(target.ty, scope, Math.min(2, depth), mutCtx)
            const oldN = freshVar('old')
            out.push(`${pad}let ${oldN} = ${CORE_MOD}::mem::replace(${tRef}, ${newV});`)
            out.push(`${pad}let _ = ${digestExpr(target.ty, oldN, false)};`)
          } else {
            const rhs = genExpr(target.ty, scope, Math.min(2, depth), mutCtx)
            out.push(`${pad}${lhs} = ${rhs};`)
          }
        }
        continue
      }
    }

    // C. Helper function call (mutating &mut params or accumulating return digest)
    if (roll < 0.60 && cfgCtx.allowedHelpers && cfgCtx.allowedHelpers.length > 0) {
      const hf = pick(cfgCtx.allowedHelpers)
      const callStr = tryBuildHelperCall(hf, scope, Math.min(2, depth), cfgCtx)
      if (callStr) {
        const rn = freshVar('res')
        const rMut = chance(0.5)
        out.push(`${pad}let ${rMut ? 'mut ' : ''}${rn}: ${hf.retTy.name} = ${callStr};`)
        scope.add(rn, hf.retTy, { isMut: rMut })
        continue
      }
    }

    // D. Nested `if / else` with possible early return / break / continue
    if (roll < 0.74) {
      const cond = genExpr(T_BOOL, scope, Math.min(2, depth), cfgCtx)
      const snap = scope.snapshotMoved()
      out.push(`${pad}if ${cond} {`)
      const thenScope = new Scope(scope, scope.loopDepth)
      genStatements(out, thenScope, indent + 4, depth - 1, cfgCtx)
      maybeEmitJump(out, thenScope, indent + 4, cfgCtx)
      const snapThen = scope.snapshotMoved()
      scope.restoreMoved(snap)
      out.push(`${pad}} else {`)
      const elseScope = new Scope(scope, scope.loopDepth)
      genStatements(out, elseScope, indent + 4, depth - 1, cfgCtx)
      maybeEmitJump(out, elseScope, indent + 4, cfgCtx)
      const snapElse = scope.snapshotMoved()
      scope.restoreMoved(snap)
      scope.mergeMoved([snapThen, snapElse])
      out.push(`${pad}}`)
      continue
    }

    // E. Nested `match` with pattern guards
    if (roll < 0.86) {
      const enumVars = scope.findReadable(
        (v) => !(cfgCtx.excludedVars && cfgCtx.excludedVars.has(v.name)) && v.ty.kind === 'enum'
      )
      if (enumVars.length > 0) {
        const ev = pick(enumVars)
        const refExpr = ev.isRef ? `(&*${ev.name})` : `(&${ev.name})`
        const armCtx = {
          ...cfgCtx,
          excludedVars: new Set([...(cfgCtx.excludedVars ?? []), ev.name]),
        }
        const snap = scope.snapshotMoved()
        const armSnaps = []
        out.push(`${pad}match ${refExpr} {`)
        const maxArms = Math.min(ev.ty.variants.length, 3)
        for (let ai = 0; ai < maxArms; ai += 1) {
          scope.restoreMoved(snap)
          const v = ev.ty.variants[ai]
          const armScope = new Scope(scope, scope.loopDepth)
          let pat
          if (v.kind === 'unit') {
            pat = `${ev.ty.name}::${v.name}`
          } else if (v.kind === 'tuple') {
            const bNames = v.fields.map(() => freshVar('m'))
            v.fields.forEach((f, k) => armScope.add(bNames[k], f.ty, { isRef: true }))
            pat = `${ev.ty.name}::${v.name}(${bNames.join(', ')})`
          } else {
            const bPairs = v.fields.map((f) => {
              const bn = freshVar('m')
              armScope.add(bn, f.ty, { isRef: true })
              return `${f.name}: ${bn}`
            })
            pat = `${ev.ty.name}::${v.name} { ${bPairs.join(', ')} }`
          }
          const useGuard = chance(0.55)
          const guardClause = useGuard ? ` if ${genExpr(T_BOOL, armScope, 1, armCtx)}` : ''
          out.push(`${pad}    ${pat}${guardClause} => {`)
          genStatements(out, armScope, indent + 8, depth - 1, armCtx)
          maybeEmitJump(out, armScope, indent + 8, armCtx)
          out.push(`${pad}    }`)
          armSnaps.push(scope.snapshotMoved())
        }
        scope.restoreMoved(snap)
        const defScope = new Scope(scope, scope.loopDepth)
        out.push(`${pad}    _ => {`)
        genStatements(out, defScope, indent + 8, Math.max(0, depth - 1), armCtx)
        out.push(`${pad}    }`)
        armSnaps.push(scope.snapshotMoved())
        scope.restoreMoved(snap)
        scope.mergeMoved(armSnaps)
        out.push(`${pad}}`)
        continue
      }
    }

    // F. Fuel-bounded loop (`for`, `while`, or labeled `'lbl: loop { ... break 'lbl val; }`)
    const loopKind = int(0, 2)
    if (loopKind === 0) {
      const iv = freshVar('i')
      const trip = int(2, 6)
      const lbl = freshLabel()
      out.push(`${pad}${lbl}: for ${iv} in 0i32..${trip}i32 {`)
      const lScope = new Scope(scope, scope.loopDepth + 1)
      lScope.add(iv, T_I32, { isMut: false })
      const nextCtx = {
        ...cfgCtx,
        loops: [...cfgCtx.loops, { label: lbl, valueTy: null }],
      }
      genStatements(out, lScope, indent + 4, depth - 1, nextCtx)
      out.push(`${pad}}`)
    } else if (loopKind === 1) {
      const fuel = freshVar('fuel')
      const trips = int(2, 5)
      const lbl = freshLabel()
      out.push(`${pad}let mut ${fuel}: i32 = ${trips}i32;`)
      out.push(`${pad}${lbl}: while ${fuel} > 0i32 {`)
      out.push(`${pad}    ${fuel} -= 1i32;`)
      const lScope = new Scope(scope, scope.loopDepth + 1)
      lScope.add(fuel, T_I32, { isMut: false }) // keep fuel strictly decreasing!
      const nextCtx = {
        ...cfgCtx,
        loops: [...cfgCtx.loops, { label: lbl, valueTy: null }],
      }
      genStatements(out, lScope, indent + 4, depth - 1, nextCtx)
      out.push(`${pad}}`)
    } else {
      // Labeled loop producing a value via `break 'lbl val` + `continue 'lbl`
      const fuel = freshVar('fuel')
      const trips = int(2, 5)
      const lbl = freshLabel()
      const outVar = freshVar('lval')
      const outMut = chance(0.5)
      const valTy = pick([T_I32, T_U32, generatedStructs[0]])
      out.push(`${pad}let mut ${fuel}: i32 = ${trips}i32;`)
      out.push(`${pad}let ${outMut ? 'mut ' : ''}${outVar}: ${valTy.name} = ${lbl}: loop {`)
      out.push(`${pad}    if ${fuel} <= 0i32 {`)
      out.push(`${pad}        break ${lbl} ${genExpr(valTy, scope, 1, cfgCtx)};`)
      out.push(`${pad}    }`)
      out.push(`${pad}    ${fuel} -= 1i32;`)
      const lScope = new Scope(scope, scope.loopDepth + 1)
      const nextCtx = {
        ...cfgCtx,
        loops: [...cfgCtx.loops, { label: lbl, valueTy: valTy }],
      }
      genStatements(out, lScope, indent + 4, depth - 1, nextCtx)
      out.push(`${pad}};`)
      scope.add(outVar, valTy, { isMut: outMut })
    }
  }
}

function maybeEmitJump(out, scope, indent, cfgCtx) {
  const pad = ' '.repeat(indent)
  if (cfgCtx.loops.length > 0 && chance(0.32)) {
    const targetLoop = pick(cfgCtx.loops)
    const cond = genExpr(T_BOOL, scope, 1, cfgCtx)
    if (chance(0.5)) {
      out.push(`${pad}if ${cond} { continue ${targetLoop.label}; }`)
    } else if (targetLoop.valueTy) {
      const val = genExpr(targetLoop.valueTy, scope, 1, cfgCtx)
      out.push(`${pad}if ${cond} { break ${targetLoop.label} ${val}; }`)
    } else {
      out.push(`${pad}if ${cond} { break ${targetLoop.label}; }`)
    }
  } else if (cfgCtx.returnTy && chance(0.22)) {
    const cond = genExpr(T_BOOL, scope, 1, cfgCtx)
    const retVal = genExpr(cfgCtx.returnTy, scope, 1, cfgCtx)
    out.push(`${pad}if ${cond} { return ${retVal}; }`)
  }
}

// ============================================================================
// 5. Random Function Call Graph (3-8 helpers + bounded recursion + closures)
// ============================================================================

const numFuncs =
  Number.isInteger(funcsOpt) && funcsOpt >= 3 && funcsOpt <= 10 ? funcsOpt : int(3, 8)
const funcDefLines = []

for (let fi = 0; fi < numFuncs; fi += 1) {
  const fname = `ast_fn_${fi}`
  const isRecursive = fi === 1 || (fi > 2 && chance(0.28))
  const hasClosure = !isRecursive && (fi === 2 || (fi > 3 && chance(0.28)))
  const hasSlice = !isRecursive && !hasClosure && (fi === 0 || chance(0.3))
  const paramCount = int(1, 3)
  const params = []

  if (isRecursive) {
    params.push({ name: 'fuel', ty: T_U32, mode: 'val', isFuel: true })
  }
  for (let pi = 0; pi < paramCount; pi += 1) {
    const pn = `p${pi}`
    if (hasClosure && pi === paramCount - 1) {
      const cKind = pick(['fn', 'fn_mut', 'fn_once'])
      params.push({ name: pn, mode: cKind, ty: T_I32 })
    } else if (hasSlice && pi === 0) {
      const isMutSlice = chance(0.5)
      params.push({ name: pn, mode: isMutSlice ? 'mut_slice' : 'slice', elemTy: T_I32, ty: T_I32 })
    } else {
      const mRoll = rng()
      if (mRoll < 0.35) {
        params.push({ name: pn, mode: 'mut_ref', ty: pick(copyTypePool) })
      } else if (mRoll < 0.6) {
        params.push({ name: pn, mode: 'ref', ty: pick(allTypePool) })
      } else {
        params.push({ name: pn, mode: 'val', ty: chance(0.7) ? pick(copyTypePool) : pick(allTypePool) })
      }
    }
  }

  const retTy = chance(0.65) ? pick(copyTypePool) : pick(allTypePool)
  const hf = {
    name: fname,
    params,
    retTy,
    isRecursive,
    hasClosureParam: hasClosure,
    hasSliceParam: hasSlice,
  }

  const sigParams = params.map((p) => {
    if (p.mode === 'val') return `${p.isFuel ? '' : 'mut '}${p.name}: ${p.ty.name}`
    if (p.mode === 'ref') return `${p.name}: &${p.ty.name}`
    if (p.mode === 'mut_ref') return `${p.name}: &mut ${p.ty.name}`
    if (p.mode === 'slice') return `${p.name}: &[${p.elemTy.name}]`
    if (p.mode === 'mut_slice') return `${p.name}: &mut [${p.elemTy.name}]`
    if (p.mode === 'fn') return `${p.name}: impl Fn(i32) -> i32`
    if (p.mode === 'fn_mut') return `mut ${p.name}: impl FnMut(i32) -> i32`
    return `${p.name}: impl FnOnce(i32) -> i32`
  })

  const bodyLines = []
  const fnScope = new Scope(null, 0)
  for (const p of params) {
    if (p.mode === 'val' && !p.isFuel) {
      fnScope.add(p.name, p.ty, { isMut: true })
    } else if (p.mode === 'ref') {
      fnScope.add(p.name, p.ty, { isRef: true, refMut: false })
    } else if (p.mode === 'mut_ref') {
      fnScope.add(p.name, p.ty, { isRef: true, refMut: true })
    }
  }

  const cfgCtx = {
    allowedHelpers: helperFuncs.slice(),
    loops: [],
    returnTy: retTy,
    inShortCircuit: false,
  }

  // Exercise slice param explicitly if present.
  for (const p of params) {
    if (p.mode === 'slice') {
      const acc = freshVar('sacc')
      bodyLines.push(`    let mut ${acc}: i32 = 0i32;`)
      bodyLines.push(`    for &_el in ${p.name}.iter() { ${acc} = ${acc}.wrapping_mul(7).wrapping_add(_el); }`)
      fnScope.add(acc, T_I32, { isMut: true })
    } else if (p.mode === 'mut_slice') {
      const acc = freshVar('msacc')
      bodyLines.push(`    let mut ${acc}: i32 = 0i32;`)
      bodyLines.push(`    for _el in ${p.name}.iter_mut() { *_el = (*_el).wrapping_add(3); ${acc} = ${acc}.wrapping_add(*_el); }`)
      fnScope.add(acc, T_I32, { isMut: true })
    }
  }

  // Exercise closure param explicitly if present.
  for (const p of params) {
    if (p.mode === 'fn' || p.mode === 'fn_mut') {
      const c1 = freshVar('cl')
      const c2 = freshVar('cl')
      bodyLines.push(`    let ${c1}: i32 = (${p.name})(${int(-25, 25)}i32);`)
      bodyLines.push(`    let ${c2}: i32 = (${p.name})(${c1}.wrapping_add(5i32));`)
      fnScope.add(c1, T_I32, { isMut: false })
      fnScope.add(c2, T_I32, { isMut: false })
    } else if (p.mode === 'fn_once') {
      const c1 = freshVar('cl')
      bodyLines.push(`    let ${c1}: i32 = (${p.name})(${int(-25, 25)}i32);`)
      fnScope.add(c1, T_I32, { isMut: false })
    }
  }

  // Bounded direct recursion!
  if (isRecursive) {
    const recExcluded = new Set(params.filter((p) => p.mode === 'mut_ref').map((p) => p.name))
    const recCtx = { ...cfgCtx, excludedVars: recExcluded, inShortCircuit: true }
    const recArgs = params.map((p) => {
      if (p.isFuel) return 'fuel - 1'
      if (p.mode === 'val') return genExpr(p.ty, fnScope, 1, recCtx)
      if (p.mode === 'ref') return p.name
      if (p.mode === 'mut_ref') return p.name
      return '0i32'
    })
    const recRes = freshVar('rec')
    bodyLines.push(`    if fuel > 0 {`)
    bodyLines.push(`        let _dg_rec = DropGuard { tag: ${allocDropTag()}i32 };`)
    bodyLines.push(`        let ${recRes} = ${fname}(${recArgs.join(', ')});`)
    bodyLines.push(`        let _ = ${digestExpr(retTy, recRes, false)};`)
    bodyLines.push(`    }`)
  }

  genStatements(bodyLines, fnScope, 4, int(1, 2), cfgCtx)

  // Fold live local digests into observable stdout occasionally and return a value of `retTy`.
  const retExpr = genExpr(retTy, fnScope, 2, cfgCtx)
  bodyLines.push(`    ${retExpr}`)

  const inlineAttr = chance(0.65) ? '#[inline(never)]\n' : ''
  funcDefLines.push(`#[forbid(unsafe_code)]\n${inlineAttr}fn ${fname}(${sigParams.join(', ')}) -> ${retTy.name} {\n${bodyLines.join('\n')}\n}`)

  // Only expose functions whose fuel param (if recursive) gets capped to small values on call.
  if (!isRecursive) {
    helperFuncs.push(hf)
  } else {
    // Wrap fuel with bounded call helper entry so callers never pass huge fuel!
    helperFuncs.push({
      ...hf,
      params: hf.params.map((p) => (p.isFuel ? { ...p, mode: 'fuel_const' } : p)),
    })
  }
}

// Patch `tryBuildHelperCall` to supply small bounded fuel for recursive helpers:
function buildCallWithFuel(hf, scope, depth, ctx) {
  return tryBuildHelperCall(hf, scope, depth, ctx)
}

// Add a mutually recursive pair (`ast_mrec_a` <-> `ast_mrec_b`) stressing spill registers & CFG!
const mrecStruct = generatedStructs[0]
funcDefLines.push(`#[forbid(unsafe_code)]
#[inline(never)]
fn ast_mrec_a(a: &mut ${mrecStruct.name}, b: &mut ${mrecStruct.name}, fuel: u32) -> i32 {
    let _dg = DropGuard { tag: ${allocDropTag()}i32 };
    let h = ${mrecStruct.digestFn}(a).wrapping_add(${mrecStruct.digestFn}(b));
    if fuel == 0 {
        return h.wrapping_add(_dg.tag);
    }
    let sub = ast_mrec_b(b, a, fuel - 1);
    h.wrapping_mul(3).wrapping_add(sub)
}

#[forbid(unsafe_code)]
#[inline(never)]
fn ast_mrec_b(x: &mut ${mrecStruct.name}, y: &mut ${mrecStruct.name}, fuel: u32) -> i32 {
    let _dg = DropGuard { tag: ${allocDropTag()}i32 };
    let h = ${mrecStruct.digestFn}(x).wrapping_sub(${mrecStruct.digestFn}(y));
    if fuel == 0 {
        return h.wrapping_sub(_dg.tag);
    }
    let sub = ast_mrec_a(y, x, fuel - 1);
    h.wrapping_add(sub.wrapping_mul(5))
}`)

// ============================================================================
// 5b. Traits & Generics, Trait Objects (dyn), Closures/HOFs, Iterators, Formatting
// ============================================================================

const traitS0 = generatedStructs[0]
const traitS1 = generatedStructs[1]
const traitESigned = generatedEnums[0]
const traitE0 = generatedEnums[1]
const traitE1 = generatedEnums[2]

const computeMul = int(3, 19)
const computeXor = int(100, 9999)
const overrideS1Default = chance(0.5)
const overrideE1Default = chance(0.5)
const dynSalt = int(5, 97)
const dynRounds = int(2, 4)
const dynMutSteps = int(3, 6)
const iterLenA = int(8, 13)
const iterLenB = int(7, 12)
const iterArrA = Array.from({ length: iterLenA }, () => int(-60, 60))
const iterArrB = Array.from({ length: iterLenB }, () => int(-50, 50))
const iterFilterMod = pick([2, 3, 4])
const iterSkip = int(1, 2)
const iterTake = int(3, 6)
const iterChunk = int(2, 4)
const iterWin = int(2, 3)
const iterFlatMul = int(2, 7)
const iterFlatXor = int(1, 31)
const fmtWidth = int(7, 12)
const fmtId = int(-999, 999)
const fmtMask = int(16, 65535)
const fmtWide = int(-50000, 50000)
const fmtFrac = pick(['0.25', '-1.50', '3.75', '-12.125', '7.5', '0.0'])
const fmtLabel = pick(['alpha', 'mires', 'fuzz-v2', 'rust_js', 'omega'])
const closureMul = int(3, 13)
const closureAdd = int(-40, 40)
const closureLoops = int(3, 6)

const advancedConstructItems = `
// --- Traits & Generics (associated types, default methods, generic wrappers, turbofish) ---
#[forbid(unsafe_code)]
trait AstCompute {
    type Acc: Copy;
    fn seed_acc(&self) -> Self::Acc;
    fn step_acc(&self, acc: Self::Acc, k: i32) -> Self::Acc;
    fn finish_acc(&self, acc: Self::Acc) -> i64;

    fn compute_chain(&self, k: i32, steps: u32) -> i64 {
        let mut acc = self.seed_acc();
        let mut i = 0u32;
        while i < steps {
            let delta = k.wrapping_add((i as i32).wrapping_mul(${computeMul}i32));
            acc = self.step_acc(acc, delta);
            i += 1;
        }
        self.finish_acc(acc) ^ ${computeXor}i64
    }
}

struct AstPair<A, B> {
    left: A,
    right: B,
}

#[forbid(unsafe_code)]
impl AstCompute for ${traitS0.name} {
    type Acc = i64;
    fn seed_acc(&self) -> i64 {
        ${traitS0.digest64Fn}(self) as i64
    }
    fn step_acc(&self, acc: i64, k: i32) -> i64 {
        acc.wrapping_mul(31).wrapping_add(k as i64).wrapping_add(${traitS0.digestFn}(self) as i64)
    }
    fn finish_acc(&self, acc: i64) -> i64 {
        acc.rotate_left(7)
    }
}

#[forbid(unsafe_code)]
impl AstCompute for ${traitS1.name} {
    type Acc = (i32, u32);
    fn seed_acc(&self) -> (i32, u32) {
        (${traitS1.digestFn}(self), (${traitS1.digest64Fn}(self) & 0xffff_ffff) as u32)
    }
    fn step_acc(&self, acc: (i32, u32), k: i32) -> (i32, u32) {
        (acc.0.wrapping_add(k), acc.1.wrapping_mul(17).wrapping_add(k as u32))
    }
    fn finish_acc(&self, acc: (i32, u32)) -> i64 {
        ((acc.0 as i64) << 16) ^ (acc.1 as i64)
    }${
  overrideS1Default
    ? `
    fn compute_chain(&self, k: i32, steps: u32) -> i64 {
        let base = self.seed_acc();
        let mut cur = base;
        for s in 0..steps {
            cur = self.step_acc(cur, k.wrapping_sub(s as i32));
        }
        self.finish_acc(cur).wrapping_add(1337i64)
    }`
    : ''
}
}

#[forbid(unsafe_code)]
impl AstCompute for ${traitESigned.name} {
    type Acc = i32;
    fn seed_acc(&self) -> i32 {
        (*self as i32).wrapping_mul(5)
    }
    fn step_acc(&self, acc: i32, k: i32) -> i32 {
        acc.wrapping_mul(7).wrapping_add(k)
    }
    fn finish_acc(&self, acc: i32) -> i64 {
        acc as i64
    }
}

#[forbid(unsafe_code)]
impl AstCompute for ${traitE0.name} {
    type Acc = u64;
    fn seed_acc(&self) -> u64 {
        ${traitE0.digest64Fn}(self)
    }
    fn step_acc(&self, acc: u64, k: i32) -> u64 {
        mix_u64(acc, (k as i64) as u64)
    }
    fn finish_acc(&self, acc: u64) -> i64 {
        acc as i64
    }
}

#[forbid(unsafe_code)]
impl AstCompute for ${traitE1.name} {
    type Acc = i64;
    fn seed_acc(&self) -> i64 {
        ${traitE1.digest64Fn}(self) as i64
    }
    fn step_acc(&self, acc: i64, k: i32) -> i64 {
        acc.wrapping_add((k as i64).wrapping_mul(13))
    }
    fn finish_acc(&self, acc: i64) -> i64 {
        acc ^ 0x5a5a_1234i64
    }${
  overrideE1Default
    ? `
    fn compute_chain(&self, k: i32, steps: u32) -> i64 {
        let mut a = self.seed_acc();
        for i in 0..steps {
            a = self.step_acc(a, k ^ (i as i32));
        }
        self.finish_acc(a).wrapping_mul(3)
    }`
    : ''
}
}

#[forbid(unsafe_code)]
impl<A: AstCompute, B: AstCompute> AstCompute for AstPair<A, B> {
    type Acc = (i64, i64);
    fn seed_acc(&self) -> (i64, i64) {
        (self.left.compute_chain(3, 2), self.right.compute_chain(-5, 2))
    }
    fn step_acc(&self, acc: (i64, i64), k: i32) -> (i64, i64) {
        (
            acc.0.wrapping_add(self.left.compute_chain(k, 1)),
            acc.1.wrapping_sub(self.right.compute_chain(k.wrapping_neg(), 1)),
        )
    }
    fn finish_acc(&self, acc: (i64, i64)) -> i64 {
        acc.0.wrapping_mul(19) ^ acc.1.rotate_right(5)
    }
}

#[forbid(unsafe_code)]
#[inline(never)]
fn apply_compute<T: AstCompute>(x: &T, k: i32) -> i64 {
    let a = x.compute_chain(k, 3);
    let b = x.finish_acc(x.step_acc(x.seed_acc(), k.wrapping_add(7)));
    a.wrapping_add(b)
}

#[forbid(unsafe_code)]
#[inline(never)]
fn combine_compute<A: AstCompute, B: AstCompute>(a: &A, b: &B, k: i32) -> i64 {
    let va = apply_compute::<A>(a, k);
    let vb = apply_compute::<B>(b, k.wrapping_mul(3).wrapping_add(1));
    va.wrapping_mul(31).wrapping_add(vb)
}

#[forbid(unsafe_code)]
#[inline(never)]
fn fold_compute_slice<T: AstCompute>(xs: &[T], init: i32) -> i64 {
    let mut acc = init as i64;
    for (idx, item) in xs.iter().enumerate() {
        let step = item.compute_chain(init.wrapping_add(idx as i32), 2);
        acc = acc.wrapping_mul(17).wrapping_add(step);
    }
    acc
}

// --- Trait objects (&dyn Trait, &mut dyn Trait, Box<dyn Trait>) ---
#[forbid(unsafe_code)]
trait AstDynOp {
    fn eval_dyn(&self, x: i32) -> i32;
    fn mix_dyn_u64(&self, h: u64) -> u64 {
        let v = self.eval_dyn((h as i32) ^ ${dynSalt}i32);
        mix_u64(h, ((v as i64) as u64) ^ (self.dyn_tag() as u64))
    }
    fn dyn_tag(&self) -> u8;
}

struct DynScale {
    factor: i32,
    bias: i32,
    guard: DropGuard,
}

#[forbid(unsafe_code)]
impl AstDynOp for ${traitS0.name} {
    fn eval_dyn(&self, x: i32) -> i32 {
        ${traitS0.digestFn}(self).wrapping_add(x.wrapping_mul(3))
    }
    fn dyn_tag(&self) -> u8 { 11 }
}

#[forbid(unsafe_code)]
impl AstDynOp for ${traitS1.name} {
    fn eval_dyn(&self, x: i32) -> i32 {
        ${traitS1.digestFn}(self).wrapping_sub(x)
    }
    fn dyn_tag(&self) -> u8 { 23 }
}

#[forbid(unsafe_code)]
impl AstDynOp for ${traitESigned.name} {
    fn eval_dyn(&self, x: i32) -> i32 {
        (*self as i32).wrapping_mul(5).wrapping_add(x)
    }
    fn dyn_tag(&self) -> u8 { 37 }
}

#[forbid(unsafe_code)]
impl AstDynOp for ${traitE0.name} {
    fn eval_dyn(&self, x: i32) -> i32 {
        ${traitE0.digestFn}(self) ^ x.rotate_left(3)
    }
    fn dyn_tag(&self) -> u8 { 41 }
}

#[forbid(unsafe_code)]
impl AstDynOp for DynScale {
    fn eval_dyn(&self, x: i32) -> i32 {
        x.wrapping_mul(self.factor).wrapping_add(self.bias).wrapping_add(self.guard.tag)
    }
    fn dyn_tag(&self) -> u8 { 59 }
}

#[forbid(unsafe_code)]
trait AstDynState {
    fn step_mut(&mut self, delta: i32) -> i64;
    fn read_state(&self) -> i64;
}

struct DynCounter {
    val: i64,
    step: i32,
}

struct DynToggle {
    acc: i64,
    flag: bool,
    guard: DropGuard,
}

#[forbid(unsafe_code)]
impl AstDynState for DynCounter {
    fn step_mut(&mut self, delta: i32) -> i64 {
        self.val = self.val.wrapping_add((delta.wrapping_mul(self.step)) as i64);
        self.step = self.step.wrapping_add(1);
        self.val
    }
    fn read_state(&self) -> i64 {
        self.val ^ (self.step as i64)
    }
}

#[forbid(unsafe_code)]
impl AstDynState for DynToggle {
    fn step_mut(&mut self, delta: i32) -> i64 {
        self.flag = !self.flag;
        if self.flag {
            self.acc = self.acc.wrapping_mul(7).wrapping_add(delta as i64);
        } else {
            self.acc = self.acc.wrapping_sub((delta ^ self.guard.tag) as i64);
        }
        self.acc
    }
    fn read_state(&self) -> i64 {
        self.acc.wrapping_add(if self.flag { 1 } else { -1 })
    }
}

#[forbid(unsafe_code)]
#[inline(never)]
fn dispatch_dyn_one(obj: &dyn AstDynOp, k: i32, h: u64) -> u64 {
    let e = obj.eval_dyn(k);
    let m = obj.mix_dyn_u64(h ^ ((e as i64) as u64));
    mix_u64(m, obj.dyn_tag() as u64)
}

#[forbid(unsafe_code)]
#[inline(never)]
fn dispatch_dyn_slice(objs: &[&dyn AstDynOp], rounds: u32, mut h: u64) -> u64 {
    for r in 0..rounds {
        for (idx, &obj) in objs.iter().enumerate() {
            let k = (r as i32).wrapping_mul(11).wrapping_add(idx as i32);
            h = dispatch_dyn_one(obj, k, h);
        }
    }
    h
}

#[forbid(unsafe_code)]
#[inline(never)]
fn dispatch_dyn_mut_loop(obj: &mut dyn AstDynState, n: u32, seed_k: i32) -> i64 {
    let mut acc = obj.read_state();
    for i in 0..n {
        let v = obj.step_mut(seed_k.wrapping_add((i as i32).wrapping_mul(5)));
        acc = acc.wrapping_mul(13).wrapping_add(v);
    }
    acc ^ obj.read_state()
}

#[forbid(unsafe_code)]
#[inline(never)]
fn dispatch_boxed_dyn(items: Vec<Box<dyn AstDynOp>>, rounds: u32) -> u64 {
    let mut h = 0x1234_5678_9abc_def0u64;
    for r in 0..rounds {
        for (i, item) in items.iter().enumerate() {
            h = dispatch_dyn_one(item.as_ref(), (r as i32).wrapping_add(i as i32), h);
        }
    }
    drop(items);
    h
}

// --- Closures & Higher-Order Functions (Fn, FnMut, FnOnce, ref/mut/move, dyn FnMut) ---
#[forbid(unsafe_code)]
#[inline(never)]
fn hof_apply_fn<F: Fn(i32) -> i32>(f: &F, xs: &[i32]) -> i64 {
    let mut acc = 0i64;
    for &x in xs {
        acc = acc.wrapping_mul(17).wrapping_add(f(x) as i64);
    }
    acc
}

#[forbid(unsafe_code)]
#[inline(never)]
fn hof_loop_fn_mut<F: FnMut(i32) -> i64>(mut f: F, n: u32, start: i32) -> i64 {
    let mut out = 0i64;
    for i in 0..n {
        out = out.wrapping_add(f(start.wrapping_add(i as i32)));
    }
    out
}

#[forbid(unsafe_code)]
#[inline(never)]
fn hof_consume_once<F: FnOnce(i64) -> i64>(f: F, init: i64) -> i64 {
    f(init.wrapping_mul(3).wrapping_add(7))
}

#[forbid(unsafe_code)]
#[inline(never)]
fn hof_dyn_fn_mut(f: &mut dyn FnMut(i32) -> i32, n: u32) -> i64 {
    let mut acc = 1i64;
    for i in 0..n {
        acc = acc.wrapping_mul(29).wrapping_add(f((i as i32).wrapping_mul(3) - 4) as i64);
    }
    acc
}

#[forbid(unsafe_code)]
#[inline(never)]
fn make_affine_closure(mul: i32, add: i32) -> impl Fn(i32) -> i32 {
    move |x: i32| x.wrapping_mul(mul).wrapping_add(add)
}

#[forbid(unsafe_code)]
#[inline(never)]
fn ast_section_closures(s0: &${traitS0.name}, d: &mut Digest64) {
    let base_arr = [${int(-20, 20)}i32, ${int(-20, 20)}i32, ${int(-20, 20)}i32, ${int(-20, 20)}i32, ${int(-20, 20)}i32];
    let s0_ref = s0;
    // 1. Fn capturing by shared reference
    let fn_by_ref = |x: i32| -> i32 {
        let base = ${traitS0.digestFn}(s0_ref);
        base.wrapping_add(x.wrapping_mul(${closureMul}i32)).wrapping_add(base_arr[(x.unsigned_abs() as usize) % base_arr.len()])
    };
    let r_fn = hof_apply_fn(&fn_by_ref, &base_arr);
    d.mix_i64(r_fn);

    // 2. FnMut capturing local state by &mut and passed both statically and as &mut dyn FnMut
    let mut running = ${int(-30, 30)}i32;
    let mut hits = 0i32;
    {
        let mut fn_mut_ref = |x: i32| -> i32 {
            hits = hits.wrapping_add(1);
            running = running.wrapping_mul(5).wrapping_add(x).wrapping_add(hits);
            running
        };
        for step in 0..${closureLoops}i32 {
            d.mix_i32(fn_mut_ref(step));
        }
        let r_dyn = hof_dyn_fn_mut(&mut fn_mut_ref, ${closureLoops}u32);
        d.mix_i64(r_dyn);
    }
    d.mix_i32(running);
    d.mix_i32(hits);

    // 3. move FnMut owning state across loop invocations
    let mut moved_acc = ${int(1, 100)}i64;
    let r_move_mut = hof_loop_fn_mut(
        move |x: i32| -> i64 {
            moved_acc = moved_acc.wrapping_mul(11).wrapping_add(x as i64);
            moved_acc
        },
        ${closureLoops}u32,
        ${closureAdd}i32,
    );
    d.mix_i64(r_move_mut);

    // 4. move FnOnce owning non-Copy DropGuard + Vec
    let guard = DropGuard { tag: ${allocDropTag()}i32 };
    let mut owned_v = Vec::new();
    owned_v.push(${int(-15, 15)}i32);
    owned_v.push(${int(-15, 15)}i32);
    owned_v.push(${int(-15, 15)}i32);
    let r_once = hof_consume_once(
        move |seed_v: i64| -> i64 {
            let mut sum = seed_v.wrapping_add(guard.tag as i64);
            for x in owned_v {
                sum = sum.wrapping_mul(7).wrapping_add(x as i64);
            }
            sum
        },
        r_fn,
    );
    d.mix_i64(r_once);

    // 5. Closure factory + nested composition
    let affine = make_affine_closure(${closureMul}i32, ${closureAdd}i32);
    let composed = |x: i32| affine(x.wrapping_add(2)) ^ affine(x.wrapping_sub(3));
    d.mix_i64(hof_apply_fn(&composed, &base_arr));
    emit_u64(d.finish());
}

// --- Iterator Chains (.iter, .enumerate, .filter, .map, .zip, .flat_map, .take, .skip, .fold, .rev, .chunks, .windows, .collect) ---
#[forbid(unsafe_code)]
#[inline(never)]
fn ast_section_iterators(d: &mut Digest64) {
    let arr_a: [i32; ${iterLenA}] = [${iterArrA.map((n) => `${n}i32`).join(', ')}];
    let arr_b: [i32; ${iterLenB}] = [${iterArrB.map((n) => `${n}i32`).join(', ')}];

    // 1. Pure fixed-array iterator chain: enumerate -> filter -> map -> skip -> take -> fold
    let fold_a: i64 = arr_a
        .iter()
        .copied()
        .enumerate()
        .filter(|(idx, v)| ((*idx as i32) + *v) % ${iterFilterMod}i32 != 0)
        .map(|(idx, v)| (v as i64).wrapping_mul(13).wrapping_add(idx as i64))
        .skip(${iterSkip})
        .take(${iterTake})
        .fold(17i64, |acc, x| acc.wrapping_mul(31).wrapping_add(x));
    d.mix_i64(fold_a);

    // 2. rev + zip over fixed arrays
    let fold_rev_zip: i64 = arr_a
        .iter()
        .copied()
        .rev()
        .zip(arr_b.iter().copied())
        .enumerate()
        .map(|(i, (a, b))| ((a.wrapping_mul(b)) as i64).wrapping_add(i as i64))
        .fold(0i64, |acc, x| acc.wrapping_mul(19) ^ x);
    d.mix_i64(fold_rev_zip);

    // 3. flat_map + filter + take + fold
    let fold_flat: i64 = arr_b
        .iter()
        .copied()
        .flat_map(|x| [x, x.wrapping_mul(${iterFlatMul}i32), x ^ ${iterFlatXor}i32])
        .filter(|&x| x != 0)
        .skip(1)
        .take(${iterTake + 4})
        .fold(99i64, |acc, x| acc.wrapping_mul(23).wrapping_add(x as i64));
    d.mix_i64(fold_flat);

    // 4. chunks + windows
    let fold_chunks: i64 = arr_a
        .chunks(${iterChunk})
        .enumerate()
        .map(|(ci, ch)| {
            let s: i64 = ch.iter().copied().fold(ci as i64, |a, x| a.wrapping_mul(7).wrapping_add(x as i64));
            s.wrapping_add(ch.len() as i64)
        })
        .fold(0i64, |acc, x| acc.wrapping_mul(37).wrapping_add(x));
    d.mix_i64(fold_chunks);

    let fold_windows: i64 = arr_b
        .windows(${iterWin})
        .filter(|w| w[0] <= w[w.len() - 1] || (w[0] ^ w[w.len() - 1]) & 1 == 0)
        .map(|w| w.iter().copied().fold(1i64, |a, x| a.wrapping_mul(11).wrapping_add(x as i64)))
        .fold(0i64, |acc, x| acc ^ x.rotate_left(3));
    d.mix_i64(fold_windows);

    // 5. collect::<Vec<_>>() + rev/zip/into_iter
    let collected: Vec<i64> = arr_a
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| *v % 2 == 0 || *v > 0)
        .map(|(i, v)| (v as i64).wrapping_mul(5).wrapping_sub(i as i64))
        .flat_map(|v| [v, v.wrapping_add(11)])
        .skip(1)
        .take(${iterTake + 3})
        .collect::<Vec<i64>>();
    d.mix_u64(collected.len() as u64);
    let zipped_vec: Vec<(i64, i32)> = collected
        .iter()
        .copied()
        .rev()
        .zip(arr_b.iter().copied())
        .collect::<Vec<(i64, i32)>>();
    d.mix_u64(zipped_vec.len() as u64);
    for (a, b) in zipped_vec {
        d.mix_i64(a.wrapping_add(b as i64));
    }

    // 6. Float iterator with canonical f64::to_bits() digesting
    let floats: [f64; 6] = [1.25f64, -2.5f64, 0.5f64, 3.75f64, -0.0f64, 4.0f64];
    let f_acc = floats
        .iter()
        .copied()
        .map(|x| x * 1.5f64 - 0.25f64)
        .fold(0x9e37_79b9_7f4a_7c15u64, |h, v| mix_u64(h, canon_f64_bits(v)));
    d.mix_u64(f_acc);
    emit_u64(fold_a as u64);
    emit_u64(fold_rev_zip as u64);
    emit_u64(f_acc);
}

// --- Formatting (core::fmt::Display, Debug, width/fill/align/precision/hex/sign, write! & format!) ---
#[derive(Debug, Clone)]
struct FmtSample {
    id: i32,
    mask: u32,
    wide: i64,
    frac: f64,
    label: &'static str,
}

#[forbid(unsafe_code)]
impl ${CORE_MOD}::fmt::Display for FmtSample {
    fn fmt(&self, f: &mut ${CORE_MOD}::fmt::Formatter<'_>) -> ${CORE_MOD}::fmt::Result {
        ${CORE_MOD}::write!(
            f,
            "[{:+06}|{:04x}|{:X}|{}|{:.2}|{:*<${fmtWidth}}]",
            self.id, self.mask, self.mask, self.wide, self.frac, self.label
        )
    }
}

struct StackFmtBuf {
    buf: [u8; 512],
    len: usize,
}

impl StackFmtBuf {
    #[forbid(unsafe_code)]
    fn new() -> Self {
        Self { buf: [0u8; 512], len: 0 }
    }
    #[forbid(unsafe_code)]
    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

#[forbid(unsafe_code)]
impl ${CORE_MOD}::fmt::Write for StackFmtBuf {
    fn write_str(&mut self, s: &str) -> ${CORE_MOD}::fmt::Result {
        for &b in s.as_bytes() {
            if self.len < self.buf.len() {
                self.buf[self.len] = b;
                self.len += 1;
            }
        }
        Ok(())
    }
}

#[forbid(unsafe_code)]
#[inline(never)]
fn ast_section_formatting(d: &mut Digest64) {
    use ${CORE_MOD}::fmt::Write as _;
    let sample = FmtSample {
        id: ${fmtId}i32,
        mask: ${fmtMask}u32,
        wide: ${fmtWide}i64,
        frac: ${fmtFrac}f64,
        label: "${fmtLabel}",
    };
    let mut sbuf = StackFmtBuf::new();
    let _ = ${CORE_MOD}::write!(
        &mut sbuf,
        "disp={} dbg={:?} hex={:#x} oct={:o} bin={:b} pad={:_>${fmtWidth}} center={:^${fmtWidth}} sign={:+}",
        sample,
        sample,
        sample.mask,
        sample.mask,
        sample.mask & 255,
        sample.label,
        sample.id,
        sample.id
    );
    d.mix_bytes(sbuf.as_bytes());
    let mut sbuf_hash = Digest64::new(0xfeed_face_cafe_beefu64);
    sbuf_hash.mix_bytes(sbuf.as_bytes());
    emit_u64(sbuf_hash.finish());${
  mode === 'std'
    ? `
    let formatted = format!(
        "std-fmt:{sample}|{:08X}|{:+07}|{:.3}|{:?}",
        sample.mask, sample.id, sample.frac, sample
    );
    let mut dyn_str = String::new();
    let _ = std::fmt::write(&mut dyn_str, format_args!("{}#{}", formatted.len(), sample));
    d.mix_str(&formatted);
    d.mix_str(&dyn_str);
    let mut str_hash = Digest64::new(0xabcd_ef01_2345_6789u64);
    str_hash.mix_str(&formatted);
    str_hash.mix_str(&dyn_str);
    emit_u64(str_hash.finish());`
    : ''
}
}
`
funcDefLines.push(advancedConstructItems)

// ============================================================================
// 6. Entry Body: Random AST Driver + Non-Escaping SoA + Mode-Specific Stress
// ============================================================================

const entryLines = []
const entryScope = new Scope(null, 0)
const entryCtx = {
  allowedHelpers: helperFuncs,
  loops: [],
  returnTy: null,
  inShortCircuit: false,
}

entryLines.push(`    let mut digest = Digest64::new(0x${(((seed + 1) * 0x9e3779b1) >>> 0).toString(16)}u64);`)

// Seed root variables of every generated struct/enum + arrays so helper calls have rich &mut targets.
for (let si = 0; si < generatedStructs.length; si += 1) {
  const st = generatedStructs[si]
  const vn = `root_s${si}`
  entryLines.push(`    let mut ${vn}: ${st.name} = ${genExpr(st, entryScope, 1, entryCtx)};`)
  entryScope.add(vn, st, { isMut: true })
}
for (let ei = 0; ei < generatedEnums.length; ei += 1) {
  const en = generatedEnums[ei]
  const vn = `root_e${ei}`
  entryLines.push(`    let mut ${vn}: ${en.name} = ${genExpr(en, entryScope, 1, entryCtx)};`)
  entryScope.add(vn, en, { isMut: true })
}
entryLines.push(`    let mut root_arr: [i32; 4] = [${int(-50, 50)}i32, ${int(-50, 50)}i32, ${int(-50, 50)}i32, ${int(-50, 50)}i32];`)
entryScope.add('root_arr', makeArrayType(T_I32, 4), { isMut: true })
entryLines.push(`    let mut root_s0_b: ${mrecStruct.name} = ${genExpr(mrecStruct, entryScope, 1, entryCtx)};`)
entryScope.add('root_s0_b', mrecStruct, { isMut: true })

// Run random CFG blocks inside `safe_rust_entry`.
genStatements(entryLines, entryScope, 4, 2, entryCtx)

// Explicitly invoke EVERY generated helper function at least once and mix/print 32-bit & 64-bit digests!
for (let hi = 0; hi < helperFuncs.length; hi += 1) {
  const hf = helperFuncs[hi]
  const call = buildCallWithFuel(hf, entryScope, 1, entryCtx)
  if (call) {
    const outN = freshVar('hout')
    entryLines.push(`    let ${outN}: ${hf.retTy.name} = ${call};`)
    entryLines.push(`    emit_i32(${digestExpr(hf.retTy, outN, false)});`)
    entryLines.push(`    digest.mix_u64(${digest64Expr(hf.retTy, outN, false)});`)
  }
}
entryLines.push(`    let mrec_out = ast_mrec_a(&mut root_s0, &mut root_s0_b, ${int(2, 4)}u32);`)
entryLines.push(`    emit_i32(mrec_out);`)
entryLines.push(`    digest.mix_i32(mrec_out);`)

// Print final 32-bit + 64-bit digests of all surviving root bindings so nothing is dead!
for (const v of entryScope.allEntries()) {
  if (!v.moved && !v.isRef) {
    entryLines.push(`    emit_i32(${digestExpr(v.ty, v.name, false)});`)
    entryLines.push(`    digest.mix_u64(${digest64Expr(v.ty, v.name, false)});`)
  }
}

// Mix explicit 64-bit integer and f64::to_bits() probe expressions into the digest.
{
  const fProbe = genExpr(T_F64, entryScope, 2, entryCtx)
  const i64Probe = genExpr(T_INTS.i64, entryScope, 2, entryCtx)
  const u64Probe = genExpr(T_INTS.u64, entryScope, 2, entryCtx)
  entryLines.push(`    let probe_f64: f64 = ${fProbe};`)
  entryLines.push(`    let probe_i64: i64 = ${i64Probe};`)
  entryLines.push(`    let probe_u64: u64 = ${u64Probe};`)
  entryLines.push(`    emit_f64_bits(probe_f64);`)
  entryLines.push(`    emit_i64(probe_i64);`)
  entryLines.push(`    emit_u64(probe_u64);`)
  entryLines.push(`    digest.mix_f64(probe_f64);`)
  entryLines.push(`    digest.mix_i64(probe_i64);`)
  entryLines.push(`    digest.mix_u64(probe_u64);`)
}

// Exercise Traits & Generics (associated types, default methods, turbofish) and Trait Objects (&dyn, &mut dyn, Box<dyn>).
{
  const freshScope = new Scope(null, 0)
  const freshCtx = { allowedHelpers: [], loops: [], returnTy: null, inShortCircuit: false }
  const freshS1A = genExpr(traitS1, freshScope, 1, freshCtx)
  const freshE1 = genExpr(traitE1, freshScope, 1, freshCtx)
  const freshS1B = genExpr(traitS1, freshScope, 1, freshCtx)
  const tagSliceInit = Array.from(
    { length: 4 },
    () => `${traitESigned.name}::${pick(traitESigned.variants).name}`
  ).join(', ')
  entryLines.push(`    // Traits & Generics`)
  entryLines.push(`    {`)
  entryLines.push(`        let t_s1: ${traitS1.name} = ${freshS1A};`)
  entryLines.push(`        let t_e1: ${traitE1.name} = ${freshE1};`)
  entryLines.push(`        let c1 = apply_compute::<${traitS0.name}>(&root_s0, ${int(-20, 20)}i32);`)
  entryLines.push(`        let c2 = combine_compute::<${traitS1.name}, ${traitE1.name}>(&t_s1, &t_e1, ${int(-20, 20)}i32);`)
  entryLines.push(`        let pair = AstPair { left: root_s0, right: root_e0 };`)
  entryLines.push(`        let c3 = apply_compute::<AstPair<${traitS0.name}, ${traitESigned.name}>>(&pair, ${int(-15, 15)}i32);`)
  entryLines.push(`        let tag_slice: [${traitESigned.name}; 4] = [${tagSliceInit}];`)
  entryLines.push(`        let c4 = fold_compute_slice::<${traitESigned.name}>(&tag_slice, ${int(-10, 10)}i32);`)
  entryLines.push(`        let c5 = combine_compute::<${traitE0.name}, ${traitS0.name}>(&root_e1, &root_s0, ${int(-15, 15)}i32);`)
  entryLines.push(`        digest.mix_i64(c1);`)
  entryLines.push(`        digest.mix_i64(c2);`)
  entryLines.push(`        digest.mix_i64(c3);`)
  entryLines.push(`        digest.mix_i64(c4);`)
  entryLines.push(`        digest.mix_i64(c5);`)
  entryLines.push(`        emit_i64(c1.wrapping_add(c2) ^ c3.wrapping_add(c4).wrapping_add(c5));`)
  entryLines.push(`        // &dyn AstDynOp slice + nested dispatch + &mut dyn AstDynState + Box<dyn AstDynOp>`)
  entryLines.push(`        let scale_local = DynScale { factor: ${int(2, 9)}i32, bias: ${int(-25, 25)}i32, guard: DropGuard { tag: ${allocDropTag()}i32 } };`)
  entryLines.push(`        let dyn_objs: [&dyn AstDynOp; 5] = [&root_s0, &t_s1, &root_e0, &root_e1, &scale_local];`)
  entryLines.push(`        let dyn_slice_h = dispatch_dyn_slice(&dyn_objs, ${dynRounds}u32, digest.finish());`)
  entryLines.push(`        digest.mix_u64(dyn_slice_h);`)
  entryLines.push(`        emit_u64(dyn_slice_h);`)
  entryLines.push(`        let mut dc = DynCounter { val: ${int(-40, 40)}i64, step: ${int(1, 7)}i32 };`)
  entryLines.push(`        let mut dt = DynToggle { acc: ${int(-40, 40)}i64, flag: ${chance(0.5) ? 'true' : 'false'}, guard: DropGuard { tag: ${allocDropTag()}i32 } };`)
  entryLines.push(`        let m1 = dispatch_dyn_mut_loop(&mut dc, ${dynMutSteps}u32, ${int(-15, 15)}i32);`)
  entryLines.push(`        let m2 = dispatch_dyn_mut_loop(&mut dt, ${dynMutSteps}u32, ${int(-15, 15)}i32);`)
  entryLines.push(`        digest.mix_i64(m1);`)
  entryLines.push(`        digest.mix_i64(m2);`)
  entryLines.push(`        emit_i64(m1 ^ m2);`)
  entryLines.push(`        let mut boxed_dyn: Vec<Box<dyn AstDynOp>> = Vec::new();`)
  entryLines.push(`        boxed_dyn.push(Box::new(root_s0));`)
  entryLines.push(`        boxed_dyn.push(Box::new(${freshS1B}));`)
  entryLines.push(`        boxed_dyn.push(Box::new(root_e0));`)
  entryLines.push(`        boxed_dyn.push(Box::new(root_e1));`)
  entryLines.push(`        boxed_dyn.push(Box::new(DynScale { factor: ${int(2, 7)}i32, bias: ${int(-20, 20)}i32, guard: DropGuard { tag: ${allocDropTag()}i32 } }));`)
  entryLines.push(`        let box_h = dispatch_boxed_dyn(boxed_dyn, ${dynRounds}u32);`)
  entryLines.push(`        digest.mix_u64(box_h);`)
  entryLines.push(`        emit_u64(box_h);`)
  entryLines.push(`    }`)
}

entryLines.push(`    ast_section_closures(&root_s0, &mut digest);`)
entryLines.push(`    ast_section_iterators(&mut digest);`)
entryLines.push(`    ast_section_formatting(&mut digest);`)

// Exercise non-escaping Vec<SoaNode> in both modes.
const soaInitVal = (f) => {
  if (f.ty.name === 'i32') return `${int(-100, 100)}i32`
  if (f.ty.name === 'u32') return `${int(1, 200)}u32`
  if (f.ty.name === 'f64') return `${int(-20, 20)} as f64 * 0.5f64`
  if (f.ty.name === 'bool') return chance(0.5) ? 'true' : 'false'
  if (f.ty.name === 'i16') return `${int(-80, 80)}i16`
  return `${int(1, 150)}u16`
}
const soaN = int(5, 8)
entryLines.push(`    // Non-escaping Vec<SoaNode>`)
entryLines.push(`    {`)
entryLines.push(`        let mut soa_v: Vec<SoaNode> = Vec::with_capacity(${soaN + 2});`)
for (let i = 0; i < soaN; i += 1) {
  entryLines.push(`        soa_v.push(SoaNode { ${soaFields.map((f) => `${f.name}: ${soaInitVal(f)}`).join(', ')} });`)
}
entryLines.push(`        emit_i32(soa_node_step(&mut soa_v));`)
entryLines.push(`    }`)

// ============================================================================
// 7. Mode-Specific Sections (`--mode std` vs `--mode no_std`)
// ============================================================================

let modeSpecificItems = ''
let modeSpecificEntry = ''

if (mode === 'no_std') {
  const btreeN = int(8, 14)
  const btLines = []
  btLines.push(`    // no_std alloc BTreeMap + String check`)
  btLines.push(`    {`)
  btLines.push(`        let mut bm: alloc::collections::BTreeMap<i32, i32> = alloc::collections::BTreeMap::new();`)
  for (let i = 0; i < btreeN; i += 1) {
    btLines.push(`        bm.insert(${int(-25, 25)}i32, ${int(-200, 200)}i32);`)
  }
  btLines.push(`        let mut s = alloc::string::String::from("ast:");`)
  btLines.push(`        let mut acc = 0i32;`)
  btLines.push(`        for (&k, &v) in &bm {`)
  btLines.push(`            acc = acc.wrapping_mul(31).wrapping_add(k).wrapping_add(v);`)
  btLines.push(`            if k >= 0 { s.push('p'); } else { s.push('n'); }`)
  btLines.push(`        }`)
  btLines.push(`        emit_i32(acc);`)
  btLines.push(`        emit_str(&s);`)
  btLines.push(`    }`)
  modeSpecificEntry = btLines.join('\n')
} else {
  // Full `std` mode stress modules:
  // 1) catch_unwind over safe panics (unwrap, assert_eq!, OOB BCE fallback, div-by-zero) + Drop counts
  // 2) HashMap/HashSet with custom constant-hash BuildHasher (collision chains + entry/retain/drain)
  // 3) BTreeMap with 200+ keys (multi-level splits/merges)
  // 4) PathBuf + Cursor/BufWriter
  // 5) f32/f64 transcendental math (mul_add, powf, round_ties_even, copysign, hypot, tan)
  // 6) Multi-yield async futures with cancellation drops and references across `.await`
  const btreeKeyCount = int(210, 255)
  const btreeStep = pick([37, 53, 71, 89, 101])
  const hashCollisionMod = pick([1, 2]) // 1 = pure constant hash; 2 = 2-bucket collision storm
  const yieldCountComplete = int(2, 4)
  const yieldCountCancel = int(3, 5)
  const cancelPollSteps = int(1, yieldCountCancel - 1)
  const fSeedA = int(1, 9) * 0.25
  const fSeedB = int(1, 7) * 0.5
  const pathSegs = pick([
    ['alpha', 'beta', 'file.rs'],
    ['root', 'sub', 'dir', 'item.tar.gz'],
    ['src', 'mod_a', 'data.json'],
    ['x', 'y', 'z', 'plain'],
  ])

  modeSpecificItems = `
#[derive(Clone, Default)]
struct ConstHasher {
    acc: u64,
    modulus: u64,
}

impl std::hash::Hasher for ConstHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.acc = self.acc.wrapping_add(b as u64);
        }
    }
    fn finish(&self) -> u64 {
        if self.modulus <= 1 { 0x1234_5678u64 } else { self.acc % self.modulus }
    }
}

#[derive(Clone, Default)]
struct ConstBuildHasher(u64);

impl std::hash::BuildHasher for ConstBuildHasher {
    type Hasher = ConstHasher;
    fn build_hasher(&self) -> ConstHasher {
        ConstHasher { acc: 0, modulus: self.0 }
    }
}

#[inline(never)]
fn std_bce_oob_loop(a: &[i32], b: &[i32], n: usize) -> i32 {
    let mut sum = 0i32;
    let mut i = 0usize;
    while i < n {
        sum = sum.wrapping_add(a[i].wrapping_mul(b[i + 1]));
        i += 1;
    }
    sum
}

struct CountdownYield {
    remaining: u32,
}

impl std::future::Future for CountdownYield {
    type Output = u32;
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<u32> {
        if self.remaining == 0 {
            std::task::Poll::Ready(1)
        } else {
            self.remaining -= 1;
            std::task::Poll::Pending
        }
    }
}

#[inline(never)]
fn std_section_catch_unwind() {
    use std::hint::black_box;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let d0 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let r_ok = catch_unwind(AssertUnwindSafe(|| {
        let _g = DropGuard { tag: ${allocDropTag()}i32 };
        42i32
    }));
    let d1 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    println!("cu_ok={} val={} drops={}", r_ok.is_ok(), r_ok.unwrap_or(-1), d1 - d0);

    // 1. Option::None.unwrap() panic with nested DropGuards
    let d2 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let r_unwrap = catch_unwind(AssertUnwindSafe(|| {
        let _g1 = DropGuard { tag: ${allocDropTag()}i32 };
        let _g2 = DropGuard { tag: ${allocDropTag()}i32 };
        let none_v: Option<i32> = black_box(None);
        none_v.unwrap()
    }));
    let d3 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    println!("cu_unwrap={} drops={}", r_unwrap.is_err(), d3 - d2);

    // 2. assert_eq! panic with DropGuard
    let d4 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let r_assert = catch_unwind(AssertUnwindSafe(|| {
        let _g1 = DropGuard { tag: ${allocDropTag()}i32 };
        let lhs = black_box(${int(1, 50)}i32);
        let rhs = black_box(${int(51, 99)}i32);
        assert_eq!(lhs, rhs);
        0i32
    }));
    let d5 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    println!("cu_assert={} drops={}", r_assert.is_err(), d5 - d4);

    // 3. Intentional OOB slice index inside hot/cold BCE loop (version_checked_loops fallback!)
    let d6 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let a = black_box(vec![3i32, 5, 7, 11]);
    let b = black_box(vec![2i32, 4, 6, 8, 10]);
    println!("bce_hot={}", std_bce_oob_loop(&a, &b, 4));
    let r_oob = catch_unwind(AssertUnwindSafe(|| {
        let _g1 = DropGuard { tag: ${allocDropTag()}i32 };
        std_bce_oob_loop(&a, &b, black_box(9))
    }));
    let d7 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    println!("cu_oob={} drops={}", r_oob.is_err(), d7 - d6);

    // 4. Integer division by zero with DropGuard
    let d8 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let r_div0 = catch_unwind(AssertUnwindSafe(|| {
        let _g1 = DropGuard { tag: ${allocDropTag()}i32 };
        let num = black_box(${int(10, 99)}i32);
        let den = black_box(0i32);
        num / den
    }));
    let d9 = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    println!("cu_div0={} drops={}", r_div0.is_err(), d9 - d8);
}

#[inline(never)]
fn std_section_hash_collisions() {
    use std::collections::{HashMap, HashSet};
    let mut map: HashMap<i32, i32, ConstBuildHasher> =
        HashMap::with_hasher(ConstBuildHasher(${hashCollisionMod}u64));
    for i in 0..32i32 {
        let k = (i.wrapping_mul(13) ^ ${int(1, 15)}) % 24;
        map.insert(k, i.wrapping_mul(7));
    }
    for i in 0..24i32 {
        map.entry(i).and_modify(|v| *v = v.wrapping_add(3)).or_insert(-i);
    }
    map.retain(|&k, &mut v| (k + v) % 3 != 0);
    let mut pairs: Vec<(i32, i32)> = map.drain().collect();
    pairs.sort();
    let mut acc = 0i32;
    for (k, v) in &pairs {
        acc = acc.wrapping_mul(31).wrapping_add(*k).wrapping_add(*v);
    }
    println!("hmap_len={} acc={}", pairs.len(), acc);

    let mut s1: HashSet<i32, ConstBuildHasher> = HashSet::with_hasher(ConstBuildHasher(1));
    let mut s2: HashSet<i32, ConstBuildHasher> = HashSet::with_hasher(ConstBuildHasher(1));
    for i in 0..18i32 {
        if i % 2 == 0 { s1.insert(i); }
        if i % 3 == 0 { s2.insert(i); }
    }
    let mut u: Vec<i32> = s1.union(&s2).copied().collect();
    u.sort();
    let mut inter: Vec<i32> = s1.intersection(&s2).copied().collect();
    inter.sort();
    let mut diff: Vec<i32> = s1.difference(&s2).copied().collect();
    diff.sort();
    println!("hset u={} i={} d={}", u.len(), inter.len(), diff.len());
}

#[inline(never)]
fn std_section_large_btreemap() {
    use std::collections::BTreeMap;
    let mut bt: BTreeMap<i32, i32> = BTreeMap::new();
    for i in 0..${btreeKeyCount}i32 {
        let k = (i.wrapping_mul(${btreeStep}) + ${int(1, 29)}) % 401;
        bt.insert(k, i.wrapping_mul(5).wrapping_sub(k));
    }
    for i in (0..401i32).step_by(3) {
        if let Some(v) = bt.get_mut(&i) {
            *v = v.wrapping_add(19);
        }
    }
    let mut removed = 0usize;
    for i in 0..401i32 {
        if i % 2 == 0 || i % 5 == 0 {
            if bt.remove(&i).is_some() {
                removed += 1;
            }
        }
    }
    let right = bt.split_off(&200);
    let mut l_acc = 0i32;
    for (&k, &v) in &bt {
        l_acc = l_acc.wrapping_mul(17).wrapping_add(k).wrapping_add(v);
    }
    let mut r_acc = 0i32;
    for (&k, &v) in &right {
        r_acc = r_acc.wrapping_mul(19).wrapping_add(k).wrapping_add(v);
    }
    println!("btree rem={} l=({},{}) r=({},{})", removed, bt.len(), l_acc, right.len(), r_acc);
}

#[inline(never)]
fn std_section_path_and_io() {
    use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
    use std::path::PathBuf;

    let mut p = PathBuf::from("/");
    for seg in [${pathSegs.map((s) => `"${s}"`).join(', ')}] {
        p.push(seg);
    }
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_owned();
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_owned();
    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_owned();
    let ncomp = p.components().count();
    p.set_extension("wasm");
    let after_ext = p.to_str().unwrap_or("").to_owned();
    let popped = p.pop();
    println!("path={} stem={} ext={} n={} after={} pop={}", fname, stem, ext, ncomp, after_ext, popped);

    let mut bw = BufWriter::with_capacity(8, Vec::new());
    bw.write_all(b"hello-mires-").unwrap();
    bw.write_all(b"std-cursor-io!").unwrap();
    bw.flush().unwrap();
    let bytes = bw.into_inner().unwrap();

    let mut cur = Cursor::new(bytes);
    let mut head = [0u8; 5];
    cur.read_exact(&mut head).unwrap();
    cur.seek(SeekFrom::Current(1)).unwrap();
    let mut rest = Vec::new();
    cur.read_to_end(&mut rest).unwrap();
    let pos = cur.position();
    let mut chk = 0u32;
    for &b in head.iter().chain(rest.iter()) {
        chk = chk.wrapping_mul(31).wrapping_add(b as u32);
    }
    println!("io pos={} chk={}", pos, chk);
}

#[inline(never)]
fn std_section_float_math() {
    use std::hint::black_box;
    // Exact IEEE-754 operations (bit-exact via canonical NaN)
    for &x in black_box(&[-2.5f64, -1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 2.5, 3.5]) {
        println!("rte64={}", canon_f64_bits(x.round_ties_even()));
    }
    for &x in black_box(&[-2.5f32, -0.5, -0.0, 0.0, 0.5, 2.5]) {
        println!("rte32={}", canon_f32_bits(x.round_ties_even()));
    }
    println!(
        "cs64={} {}",
        canon_f64_bits(1.5f64.copysign(-0.0)),
        canon_f64_bits((-0.0f64).copysign(2.0))
    );
    println!(
        "cs32={} {}",
        canon_f32_bits(1.5f32.copysign(-0.0)),
        canon_f32_bits((-0.0f32).copysign(2.0))
    );
    // Exact binary-fraction mul_add, powf, hypot, tan
    let fma64 = black_box(${fSeedA}f64).mul_add(black_box(${fSeedB}f64), black_box(-0.75f64));
    let fma32 = black_box(${fSeedA}f32).mul_add(black_box(${fSeedB}f32), black_box(0.25f32));
    println!("fma={} {}", canon_f64_bits(fma64), canon_f32_bits(fma32));
    println!(
        "pow_exact={} {} {}",
        canon_f64_bits(black_box(2.0f64).powf(black_box(3.0))),
        canon_f64_bits(black_box(4.0f64).powf(black_box(0.5))),
        canon_f32_bits(black_box(2.0f32).powf(black_box(4.0)))
    );
    println!(
        "hypot_exact={} {}",
        canon_f64_bits(black_box(3.0f64).hypot(black_box(4.0))),
        canon_f32_bits(black_box(3.0f32).hypot(black_box(4.0)))
    );
    println!(
        "tan_zero={} {}",
        canon_f64_bits(black_box(0.0f64).tan()),
        canon_f64_bits(black_box(-0.0f64).tan())
    );
    // Quantized transcendental checks (avoids 1-ULP platform libm variance while catching real bugs)
    let q = |v: f64| -> i64 { (v * 10_000.0).round() as i64 };
    println!(
        "trans_q={} {} {} {}",
        q(black_box(0.5f64).tan()),
        q(black_box(1.25f64).hypot(black_box(2.75))),
        q(black_box(2.5f64).powf(black_box(1.5))),
        q(black_box(0.4f32).tan() as f64)
    );
}

#[inline(never)]
fn std_section_async_cancel() {
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    let w = Waker::noop();
    let mut cx = Context::from_waker(w);

    // 1. Multi-yield async future holding &mut ref and DropGuard across .await to completion
    let mut shared = ${int(10, 50)}i32;
    let out_val = {
        let mut fut = Box::pin(async {
            let _outer = DropGuard { tag: ${allocDropTag()}i32 };
            let slot: &mut i32 = &mut shared;
            let mut acc = *slot;
            for step in 0..${yieldCountComplete}u32 {
                let _inner = DropGuard { tag: ${allocDropTag()}i32.wrapping_add(step as i32) };
                let tick = CountdownYield { remaining: 1 }.await;
                *slot = (*slot).wrapping_add(tick as i32).wrapping_add(step as i32);
                acc = acc.wrapping_add(*slot);
            }
            acc
        });
        let mut polls = 0u32;
        loop {
            polls += 1;
            match Pin::as_mut(&mut fut).poll(&mut cx) {
                Poll::Ready(v) => break (v, polls),
                Poll::Pending => {}
            }
        }
    };
    println!("async_done={} polls={} shared={}", out_val.0, out_val.1, shared);

    // 2. Cancelled multi-yield async future: poll partway while holding DropGuards + ref across .await, then drop!
    let mut cancel_obs = 100i32;
    let d_before = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    {
        let mut fut = Box::pin(async {
            let _g_top = DropGuard { tag: ${allocDropTag()}i32 };
            let r: &mut i32 = &mut cancel_obs;
            *r += 7;
            let _g_mid = DropGuard { tag: ${allocDropTag()}i32 };
            let _ = CountdownYield { remaining: ${yieldCountCancel} }.await;
            *r += 999; // unreachable because cancelled!
            let _g_never = DropGuard { tag: ${allocDropTag()}i32 };
            *r
        });
        for _ in 0..${cancelPollSteps} {
            let p = Pin::as_mut(&mut fut).poll(&mut cx);
            assert!(matches!(p, Poll::Pending));
        }
        drop(fut);
    }
    let d_after = DROP_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    println!("async_cancel obs={} drops={}", cancel_obs, d_after - d_before);
}

struct RcNode {
    id: u32,
    weight: i64,
    children: Vec<std::rc::Rc<std::cell::RefCell<RcNode>>>,
    parent: Option<std::rc::Weak<std::cell::RefCell<RcNode>>>,
    guard: DropGuard,
}

#[forbid(unsafe_code)]
#[inline(never)]
fn std_section_rc_refcell(d: &mut Digest64) {
    use std::cell::RefCell;
    use std::rc::{Rc, Weak};

    let make_node = |id: u32, weight: i64, tag: i32| -> Rc<RefCell<RcNode>> {
        Rc::new(RefCell::new(RcNode {
            id,
            weight,
            children: Vec::new(),
            parent: None,
            guard: DropGuard { tag },
        }))
    };

    let n0 = make_node(1, ${int(10, 90)}i64, ${allocDropTag()}i32);
    let n1 = make_node(2, ${int(-80, 80)}i64, ${allocDropTag()}i32);
    let n2 = make_node(3, ${int(5, 120)}i64, ${allocDropTag()}i32);
    let n3 = make_node(4, ${int(-50, 50)}i64, ${allocDropTag()}i32);

    let n1_alias = Rc::clone(&n1);
    let n3_alias = Rc::clone(&n3);
    let w_n0: Weak<RefCell<RcNode>> = Rc::downgrade(&n0);
    let w_n2: Weak<RefCell<RcNode>> = Rc::downgrade(&n2);

    n1.borrow_mut().parent = Some(Rc::downgrade(&n0));
    n2.borrow_mut().parent = Some(Rc::downgrade(&n0));
    n3.borrow_mut().parent = Some(Rc::downgrade(&n1));

    n0.borrow_mut().children.push(Rc::clone(&n1));
    n0.borrow_mut().children.push(Rc::clone(&n2));
    n1.borrow_mut().children.push(Rc::clone(&n3));
    n2.borrow_mut().children.push(Rc::clone(&n3));

    // Check Rc::ptr_eq, strong_count, weak_count, and RefCell borrow conflict behavior
    let eq_same = Rc::ptr_eq(&n1, &n1_alias);
    let eq_diff = Rc::ptr_eq(&n1, &n2);
    let sc_n3 = Rc::strong_count(&n3) as u32;
    let wc_n0 = Rc::weak_count(&n0) as u32;
    let (try_imm_ok, try_mut_err) = {
        let _b = n1.borrow();
        (n1_alias.try_borrow().is_ok(), n1_alias.try_borrow_mut().is_err())
    };
    let try_mut_after_ok = n1_alias.try_borrow_mut().is_ok();

    // Mutate shared nodes through aliases & Weak::upgrade
    {
        let mut b = n3_alias.borrow_mut();
        b.weight = b.weight.wrapping_mul(3).wrapping_add(${int(1, 29)}i64);
    }
    if let Some(up0) = w_n0.upgrade() {
        let mut b = up0.borrow_mut();
        b.weight = b.weight.wrapping_add(17);
    }
    if let Some(up2) = w_n2.upgrade() {
        let p_w = up2
            .borrow()
            .parent
            .as_ref()
            .and_then(Weak::upgrade)
            .map_or(0i64, |p| p.borrow().weight);
        let mut b = up2.borrow_mut();
        b.weight = b.weight.wrapping_add(p_w);
    }

    // Iterative DAG traversal hashing all reachable weights & ids
    let mut stack: Vec<Rc<RefCell<RcNode>>> = vec![Rc::clone(&n0)];
    let mut graph_h = Digest64::new(0x3141_5926_5358_9793u64);
    while let Some(cur) = stack.pop() {
        let borrowed = cur.borrow();
        graph_h.mix_u64(borrowed.id as u64);
        graph_h.mix_i64(borrowed.weight);
        graph_h.mix_u64(Rc::strong_count(&cur) as u64);
        for ch in &borrowed.children {
            stack.push(Rc::clone(ch));
        }
    }

    // Drop ephemeral Rc and verify Weak::upgrade fails after strong count hits 0
    let w_ephemeral = {
        let eph = make_node(99, ${int(100, 300)}i64, ${allocDropTag()}i32);
        let w = Rc::downgrade(&eph);
        let live_ok = w.upgrade().is_some();
        d.mix_u64(if live_ok { 1 } else { 0 });
        w
    };
    let dead_none = w_ephemeral.upgrade().is_none();
    let dead_sc = w_ephemeral.strong_count() as u32;

    d.mix_u64(graph_h.finish());
    d.mix_u64(
        ((eq_same as u64) << 0)
            | ((eq_diff as u64) << 1)
            | ((try_imm_ok as u64) << 2)
            | ((try_mut_err as u64) << 3)
            | ((try_mut_after_ok as u64) << 4)
            | ((dead_none as u64) << 5),
    );
    d.mix_u64(((sc_n3 as u64) << 16) ^ ((wc_n0 as u64) << 8) ^ (dead_sc as u64));
    println!(
        "rc_refcell h={} eq=({},{}) try=({},{},{}) sc={} wc={} dead=({},{})",
        graph_h.finish(),
        eq_same,
        eq_diff,
        try_imm_ok,
        try_mut_err,
        try_mut_after_ok,
        sc_n3,
        wc_n0,
        dead_none,
        dead_sc
    );
}

struct UnwindSentinel {
    id: u32,
    log: std::rc::Rc<std::cell::RefCell<Vec<u32>>>,
}

impl Drop for UnwindSentinel {
    #[forbid(unsafe_code)]
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
    }
}

struct BoxedSentinel {
    id: u32,
    inner: UnwindSentinel,
}

#[forbid(unsafe_code)]
impl AstDynOp for BoxedSentinel {
    fn eval_dyn(&self, x: i32) -> i32 {
        x.wrapping_add(self.id as i32)
    }
    fn dyn_tag(&self) -> u8 {
        (self.id & 0xff) as u8
    }
}

#[forbid(unsafe_code)]
fn hash_drop_log(log: &[u32]) -> u64 {
    let mut h = Digest64::new(0x0123_4567_89ab_cdefu64);
    h.mix_u64(log.len() as u64);
    for &id in log {
        h.mix_u64(id as u64);
    }
    h.finish()
}

#[forbid(unsafe_code)]
#[inline(never)]
fn unwind_inner_frame(
    log: &std::rc::Rc<std::cell::RefCell<Vec<u32>>>,
    trigger: u32,
    do_panic: bool,
) -> i32 {
    use std::hint::black_box;
    use std::rc::Rc;

    let _s1 = UnwindSentinel { id: 101, log: Rc::clone(log) };
    let _pair = (
        UnwindSentinel { id: 102, log: Rc::clone(log) },
        UnwindSentinel { id: 103, log: Rc::clone(log) },
    );
    let _vec = vec![
        UnwindSentinel { id: 104, log: Rc::clone(log) },
        UnwindSentinel { id: 105, log: Rc::clone(log) },
    ];
    let _boxed: Box<dyn AstDynOp> = Box::new(BoxedSentinel {
        id: 106,
        inner: UnwindSentinel { id: 107, log: Rc::clone(log) },
    });
    let dyn_val = _boxed.eval_dyn(7);
    if do_panic {
        match trigger % 4 {
            0 => panic!("sentinel-unwind-0"),
            1 => {
                let none_v: Option<i32> = black_box(None);
                return none_v.unwrap();
            }
            2 => {
                assert_eq!(black_box(11i32), black_box(22i32));
            }
            _ => {
                let sl: &[i32] = black_box(&[10i32, 20]);
                return sl[black_box(5usize)];
            }
        }
    }
    let _s_tail = UnwindSentinel { id: 108, log: Rc::clone(log) };
    dyn_val.wrapping_add(_vec.len() as i32)
}

#[forbid(unsafe_code)]
#[inline(never)]
fn std_section_drop_during_unwind(d: &mut Digest64) {
    use std::cell::RefCell;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::rc::Rc;

    // 1. Normal return drop order
    let log_norm = Rc::new(RefCell::new(Vec::<u32>::new()));
    let r_norm = catch_unwind(AssertUnwindSafe(|| {
        let _outer1 = UnwindSentinel { id: 1, log: Rc::clone(&log_norm) };
        let res = unwind_inner_frame(&log_norm, ${int(0, 3)}u32, false);
        let _outer2 = UnwindSentinel { id: 2, log: Rc::clone(&log_norm) };
        res
    }));
    let h_norm = hash_drop_log(&log_norm.borrow());
    d.mix_u64(h_norm);
    println!("unwind_drop_norm ok={} len={} h={}", r_norm.is_ok(), log_norm.borrow().len(), h_norm);

    // 2. Multi-frame unwind drop order across tuple, Vec, Box<dyn AstDynOp>, and outer frame
    let log_panic = Rc::new(RefCell::new(Vec::<u32>::new()));
    let r_panic = catch_unwind(AssertUnwindSafe(|| {
        let _outer1 = UnwindSentinel { id: 11, log: Rc::clone(&log_panic) };
        let _outer2 = UnwindSentinel { id: 12, log: Rc::clone(&log_panic) };
        unwind_inner_frame(&log_panic, ${int(0, 3)}u32, true)
    }));
    let h_panic = hash_drop_log(&log_panic.borrow());
    d.mix_u64(h_panic);
    println!("unwind_drop_panic err={} len={} h={}", r_panic.is_err(), log_panic.borrow().len(), h_panic);

    // 3. Loop unwind after partial iterations
    let log_loop = Rc::new(RefCell::new(Vec::<u32>::new()));
    let r_loop = catch_unwind(AssertUnwindSafe(|| {
        let _before = UnwindSentinel { id: 200, log: Rc::clone(&log_loop) };
        for i in 0..4u32 {
            let _iter_g = UnwindSentinel { id: 210 + i, log: Rc::clone(&log_loop) };
            if i == ${int(1, 3)}u32 {
                let _inner_g = UnwindSentinel { id: 250 + i, log: Rc::clone(&log_loop) };
                panic!("loop-unwind");
            }
        }
    }));
    let h_loop = hash_drop_log(&log_loop.borrow());
    d.mix_u64(h_loop);
    println!("unwind_drop_loop err={} len={} h={}", r_loop.is_err(), log_loop.borrow().len(), h_loop);

    // 4. Nested catch_unwind preserving outer frame sentinels
    let log_nested = Rc::new(RefCell::new(Vec::<u32>::new()));
    let r_nested = catch_unwind(AssertUnwindSafe(|| {
        let _top = UnwindSentinel { id: 300, log: Rc::clone(&log_nested) };
        let inner = catch_unwind(AssertUnwindSafe(|| {
            let _in_a = UnwindSentinel { id: 301, log: Rc::clone(&log_nested) };
            let _in_b = UnwindSentinel { id: 302, log: Rc::clone(&log_nested) };
            panic!("nested-inner");
        }));
        let _after = UnwindSentinel { id: 303, log: Rc::clone(&log_nested) };
        inner.is_err()
    }));
    let h_nested = hash_drop_log(&log_nested.borrow());
    d.mix_u64(h_nested);
    println!("unwind_drop_nested ok={} len={} h={}", r_nested.is_ok(), log_nested.borrow().len(), h_nested);
}
`

  modeSpecificEntry = `    std_section_catch_unwind();
    std_section_rc_refcell(&mut digest);
    std_section_drop_during_unwind(&mut digest);
    std_section_hash_collisions();
    std_section_large_btreemap();
    std_section_path_and_io();
    std_section_float_math();
    std_section_async_cancel();`
}

// ============================================================================
// 7b. Post-Dec-16 Surfaces Section (both no_std and std)
//   - Rc::make_mut / Weak / Rc::new_cyclic
//   - Generic multi-impl traits (monomorphic + dyn Trait<T>)
//   - Cell<Vec<T>> & Cell<String>
//   - HashMap (std) / BTreeMap mem::take & ZST () keys
//   - In-place union writes (Copy + ManuallyDrop<DropGuard>)
//   - #[repr(C)] prefix casts (&Outer -> &Head / &mut Outer -> &mut Head)
// ============================================================================

const ALLOC_MOD = mode === 'std' ? 'std' : 'alloc'
const postDec16SeedA = int(3, 45)
const postDec16SeedB = int(-30, 30) || 11
const postDec16Tag1 = allocDropTag()
const postDec16Tag2 = allocDropTag()

const postDec16StdHashBlock =
  mode === 'std'
    ? `
    // HashMap mem::take & ZST () keys (std)
    {
        use std::collections::{HashMap, HashSet};
        let mut hm_zst: HashMap<(), i64> = HashMap::new();
        hm_zst.insert((), ${postDec16SeedA}i64);
        let z_before = hm_zst.get(&()).copied().unwrap_or(-1);
        *hm_zst.entry(()).or_insert(0) += ${postDec16SeedB}i64;
        let z_mid = hm_zst.len() as i64;
        let hm_taken = std::mem::take(&mut hm_zst);
        let z_after = hm_zst.len() as i64;
        let mut hs_zst: HashSet<()> = HashSet::new();
        let ins1 = hs_zst.insert(());
        let ins2 = hs_zst.insert(());
        let hs_taken = std::mem::take(&mut hs_zst);
        d.mix_i64(z_before.wrapping_mul(31).wrapping_add(z_mid).wrapping_add(z_after * 7));
        d.mix_i64(hm_taken.get(&()).copied().unwrap_or(-9));
        d.mix_i64((ins1 as i64) * 10 + (ins2 as i64) + (hs_taken.len() as i64) * 100 + (hs_zst.len() as i64));

        let mut hm: HashMap<u32, String> = HashMap::new();
        hm.insert(1, String::from("a:ö"));
        hm.insert(2, String::from("b:🪐"));
        let l0 = hm.len() as i64;
        let prev = std::mem::take(&mut hm);
        let l1 = hm.len() as i64;
        hm.insert(3, String::from("c:п"));
        let l2 = hm.len() as i64;
        let plen = prev.get(&2).map_or(0usize, |s| s.len()) as i64;
        d.mix_i64(l0 * 100 + l1 * 10 + l2 + plen * 1000);
    }`
    : ''

const postDec16Items = `
trait PostDec16Transform<T> {
    fn apply(&self, x: T) -> i64;
    fn tag(&self) -> u32;
}

struct PdAdd { k: i32 }
struct PdMul { k: i32 }
struct PdXor { k: i32 }

impl PostDec16Transform<i32> for PdAdd {
    fn apply(&self, x: i32) -> i64 { (x.wrapping_add(self.k)) as i64 }
    fn tag(&self) -> u32 { 1 }
}
impl PostDec16Transform<u64> for PdAdd {
    fn apply(&self, x: u64) -> i64 { x.wrapping_add(self.k as u64) as i64 }
    fn tag(&self) -> u32 { 11 }
}
impl PostDec16Transform<i32> for PdMul {
    fn apply(&self, x: i32) -> i64 { (x.wrapping_mul(self.k)) as i64 }
    fn tag(&self) -> u32 { 2 }
}
impl PostDec16Transform<u64> for PdMul {
    fn apply(&self, x: u64) -> i64 { x.wrapping_mul((self.k.unsigned_abs() as u64) | 1) as i64 }
    fn tag(&self) -> u32 { 12 }
}
impl PostDec16Transform<i32> for PdXor {
    fn apply(&self, x: i32) -> i64 { (x ^ self.k) as i64 }
    fn tag(&self) -> u32 { 3 }
}
impl PostDec16Transform<u64> for PdXor {
    fn apply(&self, x: u64) -> i64 { (x ^ (self.k as u64)) as i64 }
    fn tag(&self) -> u32 { 13 }
}

#[derive(Clone)]
struct PdRcNode {
    val: i32,
    me: ${ALLOC_MOD}::rc::Weak<PdRcNode>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PdPrefixHead {
    tag: u32,
    val: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PdPrefixOuter {
    head: PdPrefixHead,
    tail: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union PdCopyUnion {
    pair: [u32; 2],
    wide: u64,
}

union PdDropUnion {
    raw: u32,
    guard: ${CORE_MOD}::mem::ManuallyDrop<DropGuard>,
}

#[allow(unsafe_code)]
#[inline(never)]
fn ast_post_dec16_union_and_prefix(seed_a: i32, seed_b: i32) -> i64 {
    // 1. #[repr(C)] prefix casts with write sandwiched between reads
    let mut outer = PdPrefixOuter {
        head: PdPrefixHead { tag: 7, val: seed_a },
        tail: 0x1000_0000_0001u64,
    };
    let r1 = unsafe {
        let hp = &*((&outer as *const PdPrefixOuter) as *const PdPrefixHead);
        (hp.tag as i64) * 31 + (hp.val as i64)
    };
    unsafe {
        let hp = &mut *((&mut outer as *mut PdPrefixOuter) as *mut PdPrefixHead);
        hp.val = hp.val.wrapping_add(seed_b);
        hp.tag = hp.tag.wrapping_add(5);
    }
    let r2 = (outer.head.tag as i64) * 31 + (outer.head.val as i64) + (outer.tail as i64);

    // 2. In-place union writes (Copy union + ManuallyDrop<DropGuard> union)
    let mut u = PdCopyUnion { pair: [outer.head.tag, outer.head.val as u32] };
    let u1 = unsafe { (u.pair[0] as i64) * 17 + (u.pair[1] as i64) };
    u.wide = (((seed_a.unsigned_abs() as u64) + 3) << 32) | (outer.head.tag as u64);
    let u2 = unsafe { (u.wide as i64) ^ ((u.wide >> 32) as i64) };
    u.pair = [outer.head.tag.wrapping_add(1), 42u32];
    let u3 = unsafe { (u.pair[0] as i64) * 13 + (u.pair[1] as i64) };

    let mut du = PdDropUnion { raw: 9 };
    let du_raw = unsafe { du.raw as i64 };
    du.guard = ${CORE_MOD}::mem::ManuallyDrop::new(DropGuard { tag: ${postDec16Tag1}i32 });
    let du_g1 = unsafe { du.guard.tag as i64 };
    unsafe { ${CORE_MOD}::mem::ManuallyDrop::drop(&mut du.guard); }
    du.guard = ${CORE_MOD}::mem::ManuallyDrop::new(DropGuard { tag: ${postDec16Tag2}i32 });
    let du_g2 = unsafe { du.guard.tag as i64 };
    unsafe { ${CORE_MOD}::mem::ManuallyDrop::drop(&mut du.guard); }

    r1.wrapping_mul(3)
        .wrapping_add(r2)
        .wrapping_add(u1)
        .wrapping_add(u2)
        .wrapping_add(u3)
        .wrapping_add(du_raw + du_g1 + du_g2)
}

#[forbid(unsafe_code)]
#[inline(never)]
fn ast_section_post_dec16(d: &mut Digest64) {
    use ${ALLOC_MOD}::collections::{BTreeMap, BTreeSet};
    use ${ALLOC_MOD}::rc::{Rc, Weak};
    use ${CORE_MOD}::cell::Cell;

    // 1. Rc::new_cyclic + Rc::make_mut + Weak
    {
        let mut r1 = Rc::new_cyclic(|me| PdRcNode {
            val: ${postDec16SeedA}i32,
            me: Weak::clone(me),
        });
        let r2 = Rc::clone(&r1);
        let w = Rc::downgrade(&r1);
        let sc0 = Rc::strong_count(&r1) as i64;
        let cyc_ok = r1.me.upgrade().map_or(-1i64, |u| u.val as i64);
        {
            let m = Rc::make_mut(&mut r1);
            m.val = m.val.wrapping_add(${postDec16SeedB}i32);
        }
        let eq_after = Rc::ptr_eq(&r1, &r2) as i64;
        let vals = (r1.val as i64) * 100 + (r2.val as i64);
        Rc::make_mut(&mut r1).val = r1.val.wrapping_add(5);
        drop(r2);
        let weak_dead = w.upgrade().is_none() as i64;
        d.mix_i64(sc0 * 17 + cyc_ok * 3 + eq_after * 11 + vals + (r1.val as i64) + weak_dead * 29);
    }

    // 2. Generic multi-impl traits (monomorphic + &dyn + Box<dyn> + Rc<dyn>)
    {
        let a = PdAdd { k: ${postDec16SeedA}i32 };
        let m = PdMul { k: ${postDec16SeedB}i32 };
        let x = PdXor { k: 13i32 };
        let objs_i32: [&dyn PostDec16Transform<i32>; 3] = [&a, &m, &x];
        let objs_u64: [&dyn PostDec16Transform<u64>; 3] = [&a, &m, &x];
        let mut acc = 0i64;
        for o in objs_i32 {
            acc = acc.wrapping_mul(31).wrapping_add(o.apply(19i32)).wrapping_add(o.tag() as i64);
        }
        for o in objs_u64 {
            acc = acc.wrapping_mul(17).wrapping_add(o.apply(0x1_0000_0007u64)).wrapping_add(o.tag() as i64);
        }
        let rc_dyn: Rc<dyn PostDec16Transform<i32>> = Rc::new(PdMul { k: 7 });
        let box_dyn: Box<dyn PostDec16Transform<u64>> = Box::new(PdAdd { k: 9 });
        acc = acc.wrapping_add(rc_dyn.apply(5)).wrapping_add(box_dyn.apply(100));
        d.mix_i64(acc);
    }

    // 3. Cell<Vec<T>> & Cell<String>
    {
        let cv: Cell<Vec<u32>> = Cell::new(${ALLOC_MOD}::vec![3u32, 7, 11]);
        let cs: Cell<${ALLOC_MOD}::string::String> = Cell::new(${ALLOC_MOD}::string::String::from("c:ö"));
        let mut v = cv.take();
        let l0 = v.len() as i64;
        v.push(19);
        v[0] = v[0].wrapping_add(4);
        let prev = cv.replace(v);
        let l1 = prev.len() as i64;
        let v2 = cv.take();
        let sum = v2.iter().copied().fold(0i64, |a, b| a.wrapping_mul(31).wrapping_add(b as i64));
        cv.set(v2);
        let mut s = cs.take();
        s.push_str(":🪐");
        let slen = s.len() as i64;
        cs.set(s);
        d.mix_i64(l0 * 100 + l1 * 10 + sum + slen * 7);
    }

    // 4. BTreeMap mem::take & ZST () keys
    {
        let mut bm_zst: BTreeMap<(), i64> = BTreeMap::new();
        bm_zst.insert((), ${postDec16SeedA}i64);
        let b0 = bm_zst.get(&()).copied().unwrap_or(-1);
        *bm_zst.entry(()).or_insert(0) += ${postDec16SeedB}i64;
        let bl0 = bm_zst.len() as i64;
        let taken = ${CORE_MOD}::mem::take(&mut bm_zst);
        let bl1 = bm_zst.len() as i64;
        let mut bs_zst: BTreeSet<()> = BTreeSet::new();
        let bi1 = bs_zst.insert(()) as i64;
        let bi2 = bs_zst.insert(()) as i64;
        let bs_taken = ${CORE_MOD}::mem::take(&mut bs_zst);
        d.mix_i64(b0 * 17 + bl0 * 100 + bl1 * 10 + taken.get(&()).copied().unwrap_or(-5) + bi1 + bi2 * 2 + (bs_taken.len() as i64) * 5);

        let mut bm: BTreeMap<i32, i32> = BTreeMap::new();
        bm.insert(1, 10);
        bm.insert(2, 20);
        let m_len0 = bm.len() as i64;
        let m_taken = ${CORE_MOD}::mem::take(&mut bm);
        let m_len1 = bm.len() as i64;
        bm.insert(3, 30);
        d.mix_i64(m_len0 * 31 + m_len1 * 7 + (m_taken.len() as i64) * 13 + (bm.len() as i64));
    }
${postDec16StdHashBlock}

    // 5 & 6. In-place union writes + #[repr(C)] prefix casts
    let up = ast_post_dec16_union_and_prefix(${postDec16SeedA}i32, ${postDec16SeedB}i32);
    d.mix_i64(up);
    emit_i64(up);
}
`

if (singleTier) {
  const chosenTier = tierOpt ?? SINGLE_TIERS[seed % SINGLE_TIERS.length]
  const stScope = new Scope(null, 0)
  const stCtx = { allowedHelpers: [], loops: [], returnTy: null, inShortCircuit: false }
  const exprA = genIntExpr(T_I32, stScope, Math.min(2, MAX_EXPR_DEPTH), stCtx)
  const exprB = genIntExpr(T_I32, stScope, Math.min(2, MAX_EXPR_DEPTH), stCtx)
  const tierCodeMap = {
    rcfree: {
      items: `
struct StRcNode { a: i32, b: u32 }
#[inline(never)]
fn st_rc_sum(x: ${ALLOC_MOD}::rc::Rc<StRcNode>, y: ${ALLOC_MOD}::rc::Rc<StRcNode>) -> i64 {
    (x.a as i64).wrapping_mul(31).wrapping_add(x.b as i64).wrapping_add((y.a as i64) * 7).wrapping_add(y.b as i64)
}`,
      body: `
    use ${ALLOC_MOD}::rc::Rc;
    let va = ${exprA};
    let vb = ${exprB};
    let n1 = Rc::new(StRcNode { a: va, b: (vb as u32) | 1 });
    let n2 = Rc::clone(&n1);
    let r1 = st_rc_sum(Rc::clone(&n1), n2);
    let n3 = Rc::new(StRcNode { a: va.wrapping_add(vb), b: 9 });
    let r2 = st_rc_sum(n1, n3);
    digest.mix_i64(r1);
    digest.mix_i64(r2);
    emit_i64(r1.wrapping_add(r2));`,
    },
    rc_counted: {
      items: `
#[derive(Clone)]
struct StCounted { a: i32, b: u32 }`,
      body: `
    use ${ALLOC_MOD}::rc::Rc;
    let va = ${exprA};
    let vb = ${exprB};
    let mut r1 = Rc::new_cyclic(|w| StCounted { a: va.wrapping_add(w.strong_count() as i32), b: 5 });
    let r2 = Rc::clone(&r1);
    let w = Rc::downgrade(&r1);
    let sc0 = Rc::strong_count(&r1) as i64;
    Rc::make_mut(&mut r1).a = r1.a.wrapping_add(vb);
    let eq = Rc::ptr_eq(&r1, &r2) as i64;
    let up = w.upgrade().map_or(-1i64, |u| u.a as i64);
    drop(r2);
    let dead = w.upgrade().is_none() as i64;
    let out = sc0 * 17 + eq * 7 + up + (r1.a as i64) * 13 + dead * 29;
    digest.mix_i64(out);
    emit_i64(out);`,
    },
    nstr: {
      items: `
#[inline(never)]
fn st_str_op(s: &str) -> i64 {
    (s.len() as i64) * 100 + (s.chars().count() as i64) * 10 + (s.contains("ö") as i64)
}`,
      body: `
    let mut s = ${ALLOC_MOD}::string::String::from("🪐ö:a");
    let snap = s.clone();
    let r1 = st_str_op(&s);
    s.push_str(":п");
    if (${exprA}) & 1 == 0 { s.push('!'); }
    let r2 = st_str_op(&s);
    let r3 = st_str_op(&snap);
    let out = r1.wrapping_mul(31).wrapping_add(r2).wrapping_add(r3 * 7).wrapping_add(snap.cmp(&s) as i64);
    digest.mix_i64(out);
    emit_i64(out);`,
    },
    soa: {
      items: `
#[derive(Clone, Copy)]
struct StSoa { x: i32, y: u32, z: f64, ok: bool }
#[inline(never)]
fn st_soa_step(recs: &mut [StSoa], d: i32) -> i64 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < recs.len() {
        recs[i].x = recs[i].x.wrapping_add(d).wrapping_add(i as i32);
        recs[i].y = recs[i].y.wrapping_add(3);
        recs[i].z += 0.5;
        recs[i].ok = !recs[i].ok;
        acc = acc.wrapping_mul(31).wrapping_add(recs[i].x as i64).wrapping_add(recs[i].y as i64).wrapping_add(recs[i].ok as i64);
        i += 1;
    }
    acc
}`,
      body: `
    let va = ${exprA};
    let vb = ${exprB};
    let mut v: Vec<StSoa> = Vec::with_capacity(8);
    for i in 0..6i32 {
        v.push(StSoa { x: va.wrapping_add(i * 3), y: (i as u32) + 1, z: (i as f64) * 0.25, ok: i % 2 == 0 });
    }
    let s1 = st_soa_step(&mut v, vb);
    let s2 = st_soa_step(&mut v, vb.wrapping_neg());
    let out = s1.wrapping_add(s2).wrapping_add(v.pop().map_or(0i64, |p| p.x as i64));
    digest.mix_i64(out);
    emit_i64(out);`,
    },
    tier1_map: {
      items: ``,
      body: `
    use std::collections::HashMap;
    let va = ${exprA};
    let vb = ${exprB};
    let mut m: HashMap<u32, i32> = HashMap::new();
    for i in 0..6u32 { m.insert(i, va.wrapping_add(i as i32)); }
    let r1 = m.get(&2).copied().unwrap_or(-1) as i64;
    *m.entry(2).or_insert(0) = m.get(&2).copied().unwrap_or(0).wrapping_add(vb);
    let r2 = m.get(&2).copied().unwrap_or(-1) as i64;
    let taken = std::mem::take(&mut m);
    let r3 = m.len() as i64;
    let r4 = taken.get(&2).copied().unwrap_or(-9) as i64;
    let out = r1.wrapping_mul(31).wrapping_add(r2 * 13).wrapping_add(r3 * 7).wrapping_add(r4);
    digest.mix_i64(out);
    emit_i64(out);`,
    },
    btree_zst: {
      items: ``,
      body: `
    use ${ALLOC_MOD}::collections::BTreeMap;
    let va = ${exprA};
    let vb = ${exprB};
    let mut m: BTreeMap<(), i64> = BTreeMap::new();
    m.insert((), va as i64);
    let r1 = m.get(&()).copied().unwrap_or(-1);
    *m.entry(()).or_insert(0) += vb as i64;
    let r2 = m.get(&()).copied().unwrap_or(-1);
    let taken = ${CORE_MOD}::mem::take(&mut m);
    let out = r1.wrapping_mul(31).wrapping_add(r2 * 13).wrapping_add(m.len() as i64).wrapping_add(taken.get(&()).copied().unwrap_or(-7));
    digest.mix_i64(out);
    emit_i64(out);`,
    },
    null_niche: {
      items: `
struct StBoxed { id: u32, v: i32 }`,
      body: `
    let va = ${exprA};
    let vb = ${exprB};
    let mut opt: Option<Box<StBoxed>> = Some(Box::new(StBoxed { id: 3, v: va }));
    let r1 = opt.as_slice().len() as i64;
    if let Some(p) = opt.as_mut_slice().first_mut() {
        p.v = p.v.wrapping_add(vb);
    }
    let r2 = opt.as_ref().map_or(-1i64, |p| p.v as i64);
    let prev = opt.take();
    let r3 = opt.as_slice().len() as i64;
    let r4 = prev.map_or(-2i64, |p| (p.id as i64) * 17 + (p.v as i64));
    let out = r1 * 100 + r2 + r3 * 7 + r4;
    digest.mix_i64(out);
    emit_i64(out);`,
    },
    cell_vec: {
      items: ``,
      body: `
    use ${CORE_MOD}::cell::Cell;
    let va = ${exprA};
    let vb = ${exprB};
    let cv: Cell<Vec<i32>> = Cell::new(${ALLOC_MOD}::vec![va, vb, 7]);
    let mut v = cv.take();
    let r1 = v.iter().copied().fold(0i64, |a, b| a.wrapping_mul(31).wrapping_add(b as i64));
    v.push(va.wrapping_add(vb));
    let old = cv.replace(v);
    let r2 = old.len() as i64;
    let v2 = cv.take();
    let r3 = v2.iter().copied().fold(0i64, |a, b| a.wrapping_mul(17).wrapping_add(b as i64));
    cv.set(v2);
    let out = r1.wrapping_add(r2 * 13).wrapping_add(r3);
    digest.mix_i64(out);
    emit_i64(out);`,
    },
    union_prefix: {
      items: `
#[repr(C)]
#[derive(Clone, Copy)]
struct StHead { tag: u32, val: i32 }
#[repr(C)]
#[derive(Clone, Copy)]
struct StOuter { head: StHead, extra: u64 }
#[repr(C)]
#[derive(Clone, Copy)]
union StUnion { pair: [u32; 2], wide: u64 }
#[allow(unsafe_code)]
#[inline(never)]
fn st_union_prefix_run(a: i32, b: i32) -> i64 {
    let mut o = StOuter { head: StHead { tag: 5, val: a }, extra: 0x10_0000_0001u64 };
    let r1 = unsafe { (&*((&o as *const StOuter) as *const StHead)).val as i64 };
    unsafe {
        let hp = &mut *((&mut o as *mut StOuter) as *mut StHead);
        hp.val = hp.val.wrapping_add(b);
        hp.tag = hp.tag.wrapping_add(2);
    }
    let mut u = StUnion { pair: [o.head.tag, o.head.val as u32] };
    let u1 = unsafe { (u.pair[0] as i64) * 31 + (u.pair[1] as i64) };
    u.wide = ((b.unsigned_abs() as u64) << 32) | (o.head.tag as u64);
    let u2 = unsafe { (u.wide as i64) ^ ((u.wide >> 32) as i64) };
    r1.wrapping_mul(7).wrapping_add(o.head.val as i64).wrapping_add(u1).wrapping_add(u2)
}`,
      body: `
    let out = st_union_prefix_run(${exprA}, ${exprB});
    digest.mix_i64(out);
    emit_i64(out);`,
    },
  }
  const tc = tierCodeMap[chosenTier]
  const emitSingleTier = () => {
    const stPreamble = (mode === 'std' ? stdPreamble : noStdPreamble).replace(
      `seed ${seed}, mode ${mode}`,
      `seed ${seed}, mode ${mode}, single-tier=${chosenTier}`
    )
    const stProgram = `${stPreamble}
${tc.items}

#[forbid(unsafe_code)]
fn safe_rust_entry() {
    let mut digest = Digest64::new(${seed}u64 ^ 0x517c_c1b7_2722_0a95u64);
${tc.body}
    emit_u64(digest.finish());
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub fn rust_entry() {
    safe_rust_entry();
}
${mode === 'std' ? stdTrailer : noStdAllocTrailer}`
    process.stdout.write(stProgram)
    process.exit(0)
  }
  globalThis.__emitSingleTier = emitSingleTier
}

// ============================================================================
// 8. Assemble Complete Program
// ============================================================================

const noStdPreamble = `//! Generated by scripts/fuzz/gen-ast.mjs — seed ${seed}, mode no_std. Do not edit by hand.
//!
//! Regenerate with: node scripts/fuzz/gen-ast.mjs ${seed} --mode no_std

#![no_std]
#![no_main]
#![deny(unsafe_code)]
#![allow(dead_code, unused_variables, unused_mut, unused_assignments, unused_labels, unreachable_code, unreachable_patterns, unused_parens, clippy::all)]

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicI32, AtomicU32, Ordering};

#[allow(unsafe_code)]
unsafe extern "C" {
    fn js_log_i32(x: i32);
    fn js_log_i64(x: i64);
    fn js_log_str(s: &str);
    fn js_abort(msg: &str) -> !;
}

static DROP_COUNT: AtomicI32 = AtomicI32::new(0);
static DROP_ORDER_HASH: AtomicU32 = AtomicU32::new(0x811c_9dc5);

#[allow(unsafe_code)]
fn emit_i32(x: i32) {
    unsafe { js_log_i32(x) }
}

#[allow(unsafe_code)]
fn emit_i64(x: i64) {
    unsafe { js_log_i64(x) }
}

#[forbid(unsafe_code)]
fn emit_u64(x: u64) {
    emit_i64(x as i64);
}

#[forbid(unsafe_code)]
fn emit_f64_bits(x: f64) {
    emit_u64(canon_f64_bits(x));
}

#[allow(unsafe_code)]
fn emit_str(s: &str) {
    unsafe { js_log_str(s) }
}

#[forbid(unsafe_code)]
fn mix_u64(acc: u64, val: u64) -> u64 {
    let mut z = acc.wrapping_mul(0x100_0000_01b3u64) ^ val.wrapping_add(0x9e37_79b9_7f4a_7c15u64);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
    z ^ (z >> 27)
}

struct Digest64 {
    state: u64,
}

#[forbid(unsafe_code)]
impl Digest64 {
    fn new(seed: u64) -> Self {
        Self { state: mix_u64(0xcbf2_9ce4_8422_2325u64, seed) }
    }
    fn mix_u64(&mut self, v: u64) {
        self.state = mix_u64(self.state, v);
    }
    fn mix_i64(&mut self, v: i64) {
        self.mix_u64(v as u64);
    }
    fn mix_i32(&mut self, v: i32) {
        self.mix_u64((v as i64) as u64);
    }
    fn mix_f64(&mut self, v: f64) {
        self.mix_u64(canon_f64_bits(v));
    }
    fn mix_bytes(&mut self, bytes: &[u8]) {
        self.mix_u64(bytes.len() as u64);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3u64);
        }
        self.mix_u64(h);
    }
    fn mix_str(&mut self, s: &str) {
        self.mix_bytes(s.as_bytes());
    }
    fn finish(&self) -> u64 {
        self.state
    }
}

#[forbid(unsafe_code)]
fn log_drop(tag: i32) {
    DROP_COUNT.fetch_add(1, Ordering::Relaxed);
    let prev = DROP_ORDER_HASH.load(Ordering::Relaxed);
    let next = prev.wrapping_mul(16777619).wrapping_add((tag as u32) ^ 0x9e37_79b9);
    DROP_ORDER_HASH.store(next, Ordering::Relaxed);
    emit_i32(tag);
}

#[forbid(unsafe_code)]
fn canon_f32_bits(x: f32) -> u32 {
    if x.is_nan() { 0x7fc0_0000u32 } else { x.to_bits() }
}

#[forbid(unsafe_code)]
fn canon_f64_bits(x: f64) -> u64 {
    if x.is_nan() { 0x7ff8_0000_0000_0000u64 } else { x.to_bits() }
}

#[allow(unsafe_code)]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    unsafe { js_abort("panic") }
}

struct DropGuard {
    tag: i32,
}

#[forbid(unsafe_code)]
impl Drop for DropGuard {
    fn drop(&mut self) {
        log_drop(self.tag);
    }
}
`

const noStdAllocTrailer = `
#[allow(unsafe_code)]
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

const stdPreamble = `//! Generated by scripts/fuzz/gen-ast.mjs — seed ${seed}, mode std. Do not edit by hand.
//!
//! Regenerate with: node scripts/fuzz/gen-ast.mjs ${seed} --mode std

#![deny(unsafe_code)]
#![allow(dead_code, unused_variables, unused_mut, unused_assignments, unused_labels, unreachable_code, unreachable_patterns, unused_parens, clippy::all)]

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

static DROP_COUNT: AtomicI32 = AtomicI32::new(0);
static DROP_ORDER_HASH: AtomicU32 = AtomicU32::new(0x811c_9dc5);

#[forbid(unsafe_code)]
fn emit_i32(x: i32) {
    println!("v:{}", x);
}

#[forbid(unsafe_code)]
fn emit_i64(x: i64) {
    println!("i64:{}", x);
}

#[forbid(unsafe_code)]
fn emit_u64(x: u64) {
    println!("u64:{}", x);
}

#[forbid(unsafe_code)]
fn emit_f64_bits(x: f64) {
    println!("f64b:{}", canon_f64_bits(x));
}

#[forbid(unsafe_code)]
fn emit_str(s: &str) {
    println!("s:{}", s);
}

#[forbid(unsafe_code)]
fn mix_u64(acc: u64, val: u64) -> u64 {
    let mut z = acc.wrapping_mul(0x100_0000_01b3u64) ^ val.wrapping_add(0x9e37_79b9_7f4a_7c15u64);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
    z ^ (z >> 27)
}

struct Digest64 {
    state: u64,
}

#[forbid(unsafe_code)]
impl Digest64 {
    fn new(seed: u64) -> Self {
        Self { state: mix_u64(0xcbf2_9ce4_8422_2325u64, seed) }
    }
    fn mix_u64(&mut self, v: u64) {
        self.state = mix_u64(self.state, v);
    }
    fn mix_i64(&mut self, v: i64) {
        self.mix_u64(v as u64);
    }
    fn mix_i32(&mut self, v: i32) {
        self.mix_u64((v as i64) as u64);
    }
    fn mix_f64(&mut self, v: f64) {
        self.mix_u64(canon_f64_bits(v));
    }
    fn mix_bytes(&mut self, bytes: &[u8]) {
        self.mix_u64(bytes.len() as u64);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3u64);
        }
        self.mix_u64(h);
    }
    fn mix_str(&mut self, s: &str) {
        self.mix_bytes(s.as_bytes());
    }
    fn finish(&self) -> u64 {
        self.state
    }
}

#[forbid(unsafe_code)]
fn log_drop(tag: i32) {
    DROP_COUNT.fetch_add(1, Ordering::Relaxed);
    let prev = DROP_ORDER_HASH.load(Ordering::Relaxed);
    let next = prev.wrapping_mul(16777619).wrapping_add((tag as u32) ^ 0x9e37_79b9);
    DROP_ORDER_HASH.store(next, Ordering::Relaxed);
    println!("d:{}", tag);
}

#[forbid(unsafe_code)]
fn canon_f32_bits(x: f32) -> u32 {
    if x.is_nan() { 0x7fc0_0000u32 } else { x.to_bits() }
}

#[forbid(unsafe_code)]
fn canon_f64_bits(x: f64) -> u64 {
    if x.is_nan() { 0x7ff8_0000_0000_0000u64 } else { x.to_bits() }
}

struct DropGuard {
    tag: i32,
}

#[forbid(unsafe_code)]
impl Drop for DropGuard {
    fn drop(&mut self) {
        log_drop(self.tag);
    }
}
`

const stdTrailer = `
#[cfg(not(mires))]
fn main() {
    rust_entry();
}
`

if (typeof globalThis.__emitSingleTier === 'function') {
  globalThis.__emitSingleTier()
}

const program = `${mode === 'std' ? stdPreamble : noStdPreamble}
${typeDefLines.join('\n\n')}

${funcDefLines.join('\n\n')}
${postDec16Items}
${modeSpecificItems}

#[forbid(unsafe_code)]
fn safe_rust_entry() {
${entryLines.join('\n')}
    ast_section_post_dec16(&mut digest);
${modeSpecificEntry}
    let final_drops = DROP_COUNT.load(Ordering::Relaxed);
    let final_drop_hash = DROP_ORDER_HASH.load(Ordering::Relaxed);
    digest.mix_i32(final_drops);
    digest.mix_u64(final_drop_hash as u64);
    emit_i32(final_drops);
    emit_i32(final_drop_hash as i32);
    emit_u64(digest.finish());
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub fn rust_entry() {
    safe_rust_entry();
}
${mode === 'std' ? stdTrailer : noStdAllocTrailer}`

process.stdout.write(program)
