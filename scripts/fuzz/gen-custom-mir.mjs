#!/usr/bin/env node
/**
 * Rustlantis-style UB-free `#![feature(custom_mir)]` MIR differential fuzzer generator.
 *
 * Usage:
 *   node scripts/fuzz/gen-custom-mir.mjs <seed> [--dialect mixed|runtime|built] [--family all|core|rc|aliasing|unsize|traits]
 *
 * Emits a self-contained, strictly UB-free Rust program exposing `pub fn show()`
 * (compatible with `scripts/fuzz/shrink.mjs` and `oracle/standalone-diff/cases/`).
 *
 * Families:
 *   - core     : pure `#![feature(custom_mir)]` kernels (scalars, SwitchInt, loops, enums, POD unions, raw ptrs)
 *   - rc       : `Rc`/`Arc`/`Weak`, `make_mut` detachment, `strong_count`/`weak_count`/`ptr::eq`/custom `Drop` toggles (`rcfree` & `rc_counted`)
 *   - aliasing : indirect writes (`Cell`, `RefCell`, closures, `mem::replace`/`swap`, raw ptrs, `Vec::retain`/`drain`/`truncate`+`push`) between two reads
 *   - unsize   : zero-length & ZST array unsizing (`[u32; 0]`, `[u32; N]`, `[(); N]`) across `&`, `Box`, `Rc`, `Arc`, `ptr::addr_eq`, `split_at_mut`, `Vec` shrink+regrow
 *   - traits   : multi-instantiation generic traits (`Tag<u8>` + `Tag<u16>`), `Box`/`Rc`/`Arc` `dyn` receivers, `&dyn AsRef<str>`, indirect `fn` pointers
 *   - all      : deterministic rotation/combination across `core` + all 4 families (default)
 *
 * Uses an abstract-interpretation MIR builder (`MirFnBuilder`) that enforces:
 *   - strictly flat 3-address MIR Rvalues (no nested expressions inside `mir!`)
 *   - balanced `StorageLive` / `StorageDead` lifetimes (no use of dead storage)
 *   - definite initialization before every read, copy, move, or transmute
 *   - active `#[repr(C)]` POD union full-byte initialization before field reads/transmutes
 *   - active `#[repr(u8)]` enum variant payload initialization + `SetDiscriminant` before reads
 *   - bounded counted loops (`2..=6` trips) with in-loop `StorageLive`/`StorageDead`
 *   - safe divisors (`(d & 0x3f) | 1`, never 0 or -1), safe shifts (`& (bits - 1)`), safe indexing (`% len`)
 *   - Stacked/Tree-Borrows-clean raw pointer provenance (`addr_of_mut!(arr)` -> `CastPtrToPtr` -> `Offset`)
 *   - target-width-independent checksums (32-bit mires == 64-bit native)
 */

import path from 'node:path';

const MASK64 = (1n << 64n) - 1n;
const VALID_DIALECTS = ['mixed', 'runtime', 'built'];
const VALID_FAMILIES = ['all', 'core', 'rc', 'aliasing', 'unsize', 'traits'];
const RC_MODES = ['rcfree', 'counted', 'weak_drop', 'dual_tier'];

class SplitMix64 {
  constructor(seed) {
    this.state = (BigInt(seed) + 0x9e3779b97f4a7c15n) & MASK64;
  }

  nextU64() {
    let z = this.state;
    this.state = (z + 0x9e3779b97f4a7c15n) & MASK64;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
    return (z ^ (z >> 31n)) & MASK64;
  }

  int(min, maxInclusive) {
    const span = BigInt(maxInclusive - min + 1);
    return min + Number(this.nextU64() % span);
  }

  bool(num = 1, den = 2) {
    return this.int(0, den - 1) < num;
  }

  pick(arr) {
    return arr[this.int(0, arr.length - 1)];
  }
}

/**
 * Abstract-interpretation UB-free custom-MIR function builder.
 *
 * Tracks storage liveness, definite initialization, active union bytes, active enum variant,
 * and array raw-pointer provenance epochs so every emitted MIR block is UB-free by construction.
 */
class MirFnBuilder {
  constructor({ name, attr, params, retTy }) {
    this.name = name;
    this.attr = attr;
    this.params = params; // [{ name, ty }]
    this.retTy = retTy;
    this.decls = []; // [{ name, ty }]
    this.blocks = []; // [{ label, stmts, term }]
    this.currentBlock = null;
    this.state = new Map();
    this.arrayEpochs = new Map();
    this.ptrEpochs = new Map();
    this.tmpCounter = 0;

    for (const p of params) {
      this.state.set(p.name, {
        ty: p.ty,
        live: true,
        init: true,
        activeVariant: null,
        unionFullInit: false,
        unionField: null,
        isParam: true,
      });
    }
    this.state.set('RET', {
      ty: retTy,
      live: true,
      init: false,
      activeVariant: null,
      unionFullInit: false,
      unionField: null,
      isParam: false,
    });
  }

  declare(name, ty) {
    if (this.state.has(name)) {
      throw new Error(`MirFnBuilder(${this.name}): duplicate local ${name}`);
    }
    this.decls.push({ name, ty });
    this.state.set(name, {
      ty,
      live: false,
      init: false,
      activeVariant: null,
      unionFullInit: false,
      unionField: null,
      isParam: false,
    });
    return name;
  }

  /**
   * Allocates a scoped temporary local, emits `StorageLive`, assigns `rhs`, and records it in
   * `scopeLocals` so `endScope(scopeLocals)` emits balanced `StorageDead` in reverse order.
   */
  scopedTemp(scopeLocals, ty, rhs, reads = []) {
    const name = `_t${this.tmpCounter++}`;
    this.declare(name, ty);
    this.storageLive(name);
    this.assign(name, rhs, reads);
    scopeLocals.push(name);
    return name;
  }

  endScope(scopeLocals) {
    while (scopeLocals.length > 0) {
      this.storageDead(scopeLocals.pop());
    }
  }

  snapshot() {
    const stateCopy = new Map();
    for (const [k, v] of this.state.entries()) {
      stateCopy.set(k, { ...v });
    }
    return {
      state: stateCopy,
      arrayEpochs: new Map(this.arrayEpochs),
      ptrEpochs: new Map(this.ptrEpochs),
    };
  }

  restore(snap) {
    this.state = new Map();
    for (const [k, v] of snap.state.entries()) {
      this.state.set(k, { ...v });
    }
    this.arrayEpochs = new Map(snap.arrayEpochs);
    this.ptrEpochs = new Map(snap.ptrEpochs);
  }

  startBlock(label, snap = null) {
    if (snap) this.restore(snap);
    const blk = { label, stmts: [], term: null };
    this.blocks.push(blk);
    this.currentBlock = blk;
    return blk;
  }

  requireBlock() {
    if (!this.currentBlock) {
      throw new Error(`MirFnBuilder(${this.name}): no active block`);
    }
    if (this.currentBlock.term !== null) {
      throw new Error(
        `MirFnBuilder(${this.name}): block ${this.currentBlock.label ?? 'entry'} already terminated`,
      );
    }
    return this.currentBlock;
  }

  requireLive(name) {
    const st = this.state.get(name);
    if (!st) throw new Error(`MirFnBuilder(${this.name}): unknown local ${name}`);
    if (!st.live) throw new Error(`MirFnBuilder(${this.name}): local ${name} is not StorageLive`);
    return st;
  }

  requireInit(name) {
    const st = this.requireLive(name);
    if (!st.init) throw new Error(`MirFnBuilder(${this.name}): read of uninitialized local ${name}`);
    return st;
  }

  storageLive(name) {
    const blk = this.requireBlock();
    const st = this.state.get(name);
    if (!st || st.isParam) throw new Error(`MirFnBuilder(${this.name}): invalid StorageLive(${name})`);
    if (st.live) throw new Error(`MirFnBuilder(${this.name}): double StorageLive(${name})`);
    st.live = true;
    st.init = false;
    st.activeVariant = null;
    st.unionFullInit = false;
    st.unionField = null;
    blk.stmts.push(`StorageLive(${name});`);
  }

  storageDead(name) {
    const blk = this.requireBlock();
    const st = this.state.get(name);
    if (!st || st.isParam) throw new Error(`MirFnBuilder(${this.name}): invalid StorageDead(${name})`);
    if (!st.live) throw new Error(`MirFnBuilder(${this.name}): double StorageDead(${name})`);
    st.live = false;
    st.init = false;
    st.activeVariant = null;
    st.unionFullInit = false;
    st.unionField = null;
    blk.stmts.push(`StorageDead(${name});`);
  }

  assign(dst, rhs, reads = []) {
    const blk = this.requireBlock();
    for (const r of reads) this.requireInit(r);
    const st = this.requireLive(dst);
    st.init = true;
    st.activeVariant = null;
    if (this.arrayEpochs.has(dst)) {
      this.arrayEpochs.set(dst, (this.arrayEpochs.get(dst) ?? 0) + 1);
    }
    blk.stmts.push(`${dst} = ${rhs};`);
  }

  assignUnionField(unionLocal, fieldName, rhs, reads = [], fullBytes = true) {
    const blk = this.requireBlock();
    for (const r of reads) this.requireInit(r);
    const st = this.requireLive(unionLocal);
    if (fullBytes) {
      st.init = true;
      st.unionFullInit = true;
    }
    st.unionField = fieldName;
    blk.stmts.push(`${unionLocal}.${fieldName} = ${rhs};`);
  }

  readUnionField(dst, unionLocal, fieldName) {
    const st = this.requireInit(unionLocal);
    if (!st.unionFullInit && st.unionField !== fieldName) {
      throw new Error(
        `MirFnBuilder(${this.name}): reading inactive union field ${unionLocal}.${fieldName} without full-byte init`,
      );
    }
    this.assign(dst, `${unionLocal}.${fieldName}`, []);
  }

  setEnumVariant(enumLocal, variantIdx, fieldWrites) {
    const blk = this.requireBlock();
    const st = this.requireLive(enumLocal);
    for (const fw of fieldWrites) {
      for (const r of fw.reads ?? []) this.requireInit(r);
      blk.stmts.push(`place!(Field(Variant(${enumLocal}, ${variantIdx}), ${fw.fieldIdx})) = ${fw.rhs};`);
    }
    blk.stmts.push(`SetDiscriminant(${enumLocal}, ${variantIdx});`);
    st.init = true;
    st.activeVariant = variantIdx;
  }

  readEnumField(dst, enumLocal, variantIdx, fieldIdx, fieldTy) {
    this.requireInit(enumLocal);
    this.assign(dst, `Field::<${fieldTy}>(Variant(${enumLocal}, ${variantIdx}), ${fieldIdx})`, []);
  }

  deriveArrayPtr(ptrLocal, arrayLocal, isMut) {
    const blk = this.requireBlock();
    this.requireInit(arrayLocal);
    const epoch = (this.arrayEpochs.get(arrayLocal) ?? 0) + 1;
    this.arrayEpochs.set(arrayLocal, epoch);
    const st = this.requireLive(ptrLocal);
    st.init = true;
    this.ptrEpochs.set(ptrLocal, { arrayLocal, epoch, isMut });
    blk.stmts.push(`${ptrLocal} = ${isMut ? 'addr_of_mut!' : 'addr_of!'}(${arrayLocal});`);
  }

  castArrayPtrToElem(elemPtr, arrPtr, srcTy, dstTy) {
    const blk = this.requireBlock();
    this.requireInit(arrPtr);
    const prov = this.ptrEpochs.get(arrPtr);
    if (!prov) throw new Error(`MirFnBuilder(${this.name}): ${arrPtr} has no tracked provenance`);
    const st = this.requireLive(elemPtr);
    st.init = true;
    this.ptrEpochs.set(elemPtr, { ...prov });
    blk.stmts.push(`${elemPtr} = CastPtrToPtr::<${srcTy}, ${dstTy}>(${arrPtr});`);
  }

  offsetElemPtr(outPtr, basePtr, countExpr, reads = []) {
    const blk = this.requireBlock();
    this.requireInit(basePtr);
    for (const r of reads) this.requireInit(r);
    const prov = this.ptrEpochs.get(basePtr);
    if (!prov) throw new Error(`MirFnBuilder(${this.name}): ${basePtr} has no tracked provenance`);
    if (this.arrayEpochs.get(prov.arrayLocal) !== prov.epoch) {
      throw new Error(`MirFnBuilder(${this.name}): stale raw pointer ${basePtr} for ${prov.arrayLocal}`);
    }
    const st = this.requireLive(outPtr);
    st.init = true;
    this.ptrEpochs.set(outPtr, { ...prov });
    blk.stmts.push(`${outPtr} = Offset(${basePtr}, ${countExpr});`);
  }

  derefRead(dst, ptrLocal) {
    const prov = this.ptrEpochs.get(ptrLocal);
    if (prov && this.arrayEpochs.get(prov.arrayLocal) !== prov.epoch) {
      throw new Error(`MirFnBuilder(${this.name}): deref of invalidated ptr ${ptrLocal}`);
    }
    this.assign(dst, `*${ptrLocal}`, [ptrLocal]);
  }

  derefWrite(ptrLocal, rhs, reads = []) {
    const blk = this.requireBlock();
    this.requireInit(ptrLocal);
    for (const r of reads) this.requireInit(r);
    const prov = this.ptrEpochs.get(ptrLocal);
    if (prov) {
      if (!prov.isMut) {
        throw new Error(`MirFnBuilder(${this.name}): write through const ptr ${ptrLocal}`);
      }
      if (this.arrayEpochs.get(prov.arrayLocal) !== prov.epoch) {
        throw new Error(`MirFnBuilder(${this.name}): write through invalidated ptr ${ptrLocal}`);
      }
    }
    blk.stmts.push(`*${ptrLocal} = ${rhs};`);
  }

  terminate(termStr, reads = []) {
    const blk = this.requireBlock();
    for (const r of reads) this.requireInit(r);
    blk.term = termStr;
  }

  emit() {
    const paramList = this.params.map((p) => `${p.name}: ${p.ty}`).join(', ');
    const lines = [
      '#[inline(never)]',
      this.attr,
      `fn ${this.name}(${paramList}) -> ${this.retTy} {`,
      '    mir! {',
      `        type RET = ${this.retTy};`,
    ];
    for (const d of this.decls) {
      lines.push(`        let ${d.name}: ${d.ty};`);
    }
    lines.push('');
    for (let i = 0; i < this.blocks.length; i += 1) {
      const blk = this.blocks[i];
      if (blk.term === null) {
        throw new Error(`MirFnBuilder(${this.name}): unterminated block ${blk.label ?? 'entry'}`);
      }
      if (i === 0) {
        lines.push('        {');
      } else {
        lines.push(`        ${blk.label} = {`);
      }
      for (const s of blk.stmts) {
        lines.push(`            ${s}`);
      }
      for (const tLine of blk.term.split('\n')) {
        lines.push(`            ${tLine}`);
      }
      lines.push('        }');
      if (i + 1 < this.blocks.length) lines.push('');
    }
    lines.push('    }');
    lines.push('}');
    return lines.join('\n');
  }
}

/**
 * Generates the primary `#[custom_mir(dialect = "runtime", phase = "optimized")]` (or `"built"`)
 * kernel exercising:
 *   1. Diamond + 4-way `SwitchInt` with unreachable decoy arm
 *   2. Counted loop (`2..=6` trips) with `StorageLive`/`StorageDead`, safe div/rem/shift
 *   3. `SetDiscriminant` + `place!(Field(Variant(...), ...))` + `Discriminant`
 *   4. `#[repr(C)]` POD union + `CastTransmute`
 *   5. `Checked(a + b / a - b / a * b)` overflow tuples
 *   6. Stacked/Tree-Borrows-clean `addr_of_mut!` + `CastPtrToPtr` + `Offset` + `CastUnsize` + `PtrMetadata`
 */
function buildPrimaryMirFn(rng, dialectAttr, fnName, isBuiltDialect) {
  const tripCount = rng.int(2, 6);
  const kAdd = rng.int(3, 97);
  const kXor = rng.int(17, 251);
  const kMul = rng.int(3, 19) | 1;
  const initUnionField = rng.pick(['as_u32', 'as_i32', 'as_halves', 'as_bytes']);
  const readUnionField = rng.pick(['as_u32', 'as_i32', 'as_halves', 'as_bytes']);
  const checkedOp = rng.pick(['+', '-', '*']);
  const ptrIdx1 = rng.int(0, 3);
  const ptrIdx2 = (ptrIdx1 + rng.int(1, 3)) % 4;
  const enumChoiceMod = rng.int(0, 3);

  const b = new MirFnBuilder({
    name: fnName,
    attr: dialectAttr,
    params: [
      { name: 'a', ty: 'i32' },
      { name: 'b', ty: 'u32' },
      { name: 'flag', ty: 'bool' },
    ],
    retTy: 'u64',
  });

  // Persistent locals spanning multiple blocks.
  const acc = b.declare('acc', 'u64');
  const sel = b.declare('sel', 'u32');
  const armVal = b.declare('arm_val', 'i32');
  const idx = b.declare('idx', 'u32');
  const limit = b.declare('limit', 'u32');
  const keepGoing = b.declare('keep_going', 'bool');

  const ev = b.declare('ev', 'MirEnum');
  const evKind = b.declare('ev_kind', 'u32');
  const disc = b.declare('disc', 'u8');
  const evOut = b.declare('ev_out', 'i32');

  // Entry block: initialize accumulator and compute 4-way selector `sel = b & 3`.
  b.startBlock(null);
  b.storageLive(acc);
  b.storageLive(sel);
  b.storageLive(armVal);
  b.assign(acc, '0x9e3779b97f4a7c15_u64');
  b.assign(sel, 'b & 3_u32', ['b']);
  const afterSelSnap = b.snapshot();
  b.terminate(
    `match ${sel} {\n    0_u32 => sw0,\n    1_u32 => sw1,\n    2_u32 => sw2,\n    3_u32 => sw3,\n    _ => dead_unreachable,\n}`,
    [sel],
  );

  // Provably unreachable decoy block (`b & 3` is always in `0..=3`).
  b.startBlock('dead_unreachable', afterSelSnap);
  b.terminate('Unreachable()');

  // 4-way SwitchInt arms converging at `sw_join`.
  b.startBlock('sw0', afterSelSnap);
  b.assign(armVal, `a + ${kAdd}_i32`, ['a']);
  b.terminate('Goto(sw_join)');

  b.startBlock('sw1', afterSelSnap);
  b.assign(armVal, `a - ${kAdd}_i32`, ['a']);
  b.terminate('Goto(sw_join)');

  b.startBlock('sw2', afterSelSnap);
  b.assign(armVal, `a * ${kMul}_i32`, ['a']);
  b.terminate('Goto(sw_join)');

  b.startBlock('sw3', afterSelSnap);
  b.assign(armVal, `a ^ ${kXor}_i32`, ['a']);
  const swJoinSnap = b.snapshot();
  b.terminate('Goto(sw_join)');

  // Diamond join + counted loop setup.
  b.startBlock('sw_join', swJoinSnap);
  b.storageDead(sel);
  {
    const sc = [];
    const armU32 = b.scopedTemp(sc, 'u32', `${armVal} as u32`, [armVal]);
    const armU64 = b.scopedTemp(sc, 'u64', `${armU32} as u64`, [armU32]);
    b.assign(acc, `${acc} ^ ${armU64}`, [acc, armU64]);
    b.endScope(sc);
  }

  b.storageLive(idx);
  b.storageLive(limit);
  b.storageLive(keepGoing);
  b.assign(idx, '0_u32');
  b.assign(limit, `${tripCount}_u32`);
  const loopHdrSnap = b.snapshot();
  b.terminate('Goto(loop_hdr)');

  // Counted loop header (`2..=6` trips).
  b.startBlock('loop_hdr', loopHdrSnap);
  b.assign(keepGoing, `${idx} < ${limit}`, [idx, limit]);
  const loopBranchSnap = b.snapshot();
  b.terminate(`match ${keepGoing} {\n    true => loop_body,\n    _ => loop_exit,\n}`, [keepGoing]);

  // Loop body: per-iteration `StorageLive`/`StorageDead`, safe signed div/rem & shift.
  b.startBlock('loop_body', loopBranchSnap);
  {
    const sc = [];
    const idxI32 = b.scopedTemp(sc, 'i32', `${idx} as i32`, [idx]);
    const stepTmp = b.scopedTemp(sc, 'i32', `${armVal} + ${idxI32}`, [armVal, idxI32]);
    // Safe positive divisor in `1..=63`: never 0 and never -1 (no MIN / -1 overflow).
    const masked = b.scopedTemp(sc, 'i32', `${stepTmp} & 63_i32`, [stepTmp]);
    const denom = b.scopedTemp(sc, 'i32', `${masked} | 1_i32`, [masked]);
    const quot = b.scopedTemp(sc, 'i32', `${stepTmp} / ${denom}`, [stepTmp, denom]);
    const rem = b.scopedTemp(sc, 'i32', `${stepTmp} % ${denom}`, [stepTmp, denom]);
    const sumShift = b.scopedTemp(sc, 'u32', `${idx} + b`, [idx, 'b']);
    const shAmt = b.scopedTemp(sc, 'u32', `${sumShift} & 31_u32`, [sumShift]);
    const shifted = b.scopedTemp(sc, 'u32', `b >> ${shAmt}`, ['b', shAmt]);
    const shiftedI32 = b.scopedTemp(sc, 'i32', `${shifted} as i32`, [shifted]);
    const qrXor = b.scopedTemp(sc, 'i32', `${quot} ^ ${rem}`, [quot, rem]);
    b.assign(armVal, `${qrXor} + ${shiftedI32}`, [qrXor, shiftedI32]);
    const armU32 = b.scopedTemp(sc, 'u32', `${armVal} as u32`, [armVal]);
    const stepU64 = b.scopedTemp(sc, 'u64', `${armU32} as u64`, [armU32]);
    const accMul = b.scopedTemp(sc, 'u64', `${acc} * 31_u64`, [acc]);
    b.assign(acc, `${accMul} ^ ${stepU64}`, [accMul, stepU64]);
    b.endScope(sc);
  }
  b.assign(idx, `${idx} + 1_u32`, [idx]);
  b.terminate('Goto(loop_hdr)');

  // Loop exit -> Enum `SetDiscriminant` + `place!(Field(Variant(...)))` + `Discriminant`.
  b.startBlock('loop_exit', loopBranchSnap);
  b.storageDead(keepGoing);
  b.storageDead(limit);
  b.storageDead(idx);

  b.storageLive(ev);
  b.storageLive(evKind);
  b.storageLive(disc);
  b.storageLive(evOut);
  {
    const sc = [];
    const bPlus = b.scopedTemp(sc, 'u32', `b + ${enumChoiceMod}_u32`, ['b']);
    b.assign(evKind, `${bPlus} & 3_u32`, [bPlus]);
    b.endScope(sc);
  }
  const evSwitchSnap = b.snapshot();
  b.terminate(
    `match ${evKind} {\n    0_u32 => ev_make0,\n    1_u32 => ev_make1,\n    2_u32 => ev_make2,\n    3_u32 => ev_make3,\n    _ => ev_unreachable,\n}`,
    [evKind],
  );

  b.startBlock('ev_unreachable', evSwitchSnap);
  b.terminate('Unreachable()');

  b.startBlock('ev_make0', evSwitchSnap);
  if (isBuiltDialect) {
    b.assign(ev, 'MirEnum::Empty');
  } else {
    b.setEnumVariant(ev, 0, []);
  }
  b.terminate('Goto(ev_check)');

  b.startBlock('ev_make1', evSwitchSnap);
  if (isBuiltDialect) {
    b.assign(ev, `MirEnum::One(${armVal})`, [armVal]);
  } else {
    b.setEnumVariant(ev, 1, [{ fieldIdx: 0, rhs: armVal, reads: [armVal] }]);
  }
  b.terminate('Goto(ev_check)');

  b.startBlock('ev_make2', evSwitchSnap);
  if (isBuiltDialect) {
    b.assign(ev, `MirEnum::Pair(${armVal}, b)`, [armVal, 'b']);
  } else {
    b.setEnumVariant(ev, 2, [
      { fieldIdx: 0, rhs: armVal, reads: [armVal] },
      { fieldIdx: 1, rhs: 'b', reads: ['b'] },
    ]);
  }
  b.terminate('Goto(ev_check)');

  b.startBlock('ev_make3', evSwitchSnap);
  {
    const sc = [];
    const u16Val = b.scopedTemp(sc, 'u16', `${armVal} as u16`, [armVal]);
    if (isBuiltDialect) {
      b.assign(ev, `MirEnum::Mixed(${u16Val}, flag)`, [u16Val, 'flag']);
    } else {
      b.setEnumVariant(ev, 3, [
        { fieldIdx: 0, rhs: u16Val, reads: [u16Val] },
        { fieldIdx: 1, rhs: 'flag', reads: ['flag'] },
      ]);
    }
    b.endScope(sc);
  }
  const evCheckSnap = b.snapshot();
  b.terminate('Goto(ev_check)');

  b.startBlock('ev_check', evCheckSnap);
  b.storageDead(evKind);
  b.assign(disc, `Discriminant(${ev})`, [ev]);
  const evMatchSnap = b.snapshot();
  b.terminate(
    `match ${disc} {\n    0_u8 => ev_arm0,\n    1_u8 => ev_arm1,\n    2_u8 => ev_arm2,\n    3_u8 => ev_arm3,\n    _ => ev_unreachable,\n}`,
    [disc],
  );

  b.startBlock('ev_arm0', evMatchSnap);
  b.assign(evOut, `${kAdd}_i32`);
  b.terminate('Goto(ev_join)');

  b.startBlock('ev_arm1', evMatchSnap);
  {
    const sc = [];
    const f0 = b.declare(`_ev1_f0`, 'i32');
    b.storageLive(f0);
    sc.push(f0);
    b.readEnumField(f0, ev, 1, 0, 'i32');
    b.assign(evOut, `${f0} + 11_i32`, [f0]);
    b.endScope(sc);
  }
  b.terminate('Goto(ev_join)');

  b.startBlock('ev_arm2', evMatchSnap);
  {
    const sc = [];
    const f0 = b.declare(`_ev2_f0`, 'i32');
    const f1 = b.declare(`_ev2_f1`, 'u32');
    b.storageLive(f0);
    b.storageLive(f1);
    sc.push(f0, f1);
    b.readEnumField(f0, ev, 2, 0, 'i32');
    b.readEnumField(f1, ev, 2, 1, 'u32');
    const f1I32 = b.scopedTemp(sc, 'i32', `${f1} as i32`, [f1]);
    b.assign(evOut, `${f0} ^ ${f1I32}`, [f0, f1I32]);
    b.endScope(sc);
  }
  b.terminate('Goto(ev_join)');

  b.startBlock('ev_arm3', evMatchSnap);
  {
    const sc = [];
    const f0 = b.declare(`_ev3_f0`, 'u16');
    const f1 = b.declare(`_ev3_f1`, 'bool');
    b.storageLive(f0);
    b.storageLive(f1);
    sc.push(f0, f1);
    b.readEnumField(f0, ev, 3, 0, 'u16');
    b.readEnumField(f1, ev, 3, 1, 'bool');
    const f0I32 = b.scopedTemp(sc, 'i32', `${f0} as i32`, [f0]);
    const f1I32 = b.scopedTemp(sc, 'i32', `${f1} as i32`, [f1]);
    b.assign(evOut, `${f0I32} + ${f1I32}`, [f0I32, f1I32]);
    b.endScope(sc);
  }
  const evJoinSnap = b.snapshot();
  b.terminate('Goto(ev_join)');

  // Join enum result into `acc`, then chain into POD union -> Checked -> Raw ptr -> finish blocks
  // (keeping each basic block compact so `mir!`'s TT-muncher stays well within default recursion limits).
  b.startBlock('ev_join', evJoinSnap);
  b.storageDead(disc);
  b.storageDead(ev);
  {
    const sc = [];
    const evU32 = b.scopedTemp(sc, 'u32', `${evOut} as u32`, [evOut]);
    const evU64 = b.scopedTemp(sc, 'u64', `${evU32} as u64`, [evU32]);
    const accMul = b.scopedTemp(sc, 'u64', `${acc} * 131_u64`, [acc]);
    b.assign(acc, `${accMul} ^ ${evU64}`, [accMul, evU64]);
    b.endScope(sc);
  }
  const podSnap = b.snapshot();
  b.terminate('Goto(pod_block)');

  // `#[repr(C)]` POD union full-byte init + cross-field read + `CastTransmute`.
  b.startBlock('pod_block', podSnap);
  {
    const sc = [];
    const pod = b.declare('pod', 'PodWord');
    b.storageLive(pod);
    sc.push(pod);

    const evU32 = b.scopedTemp(sc, 'u32', `${evOut} as u32`, [evOut]);
    const podSeed = b.scopedTemp(sc, 'u32', `b ^ ${evU32}`, ['b', evU32]);
    const writePod = (fieldName, valLocal) => {
      if (isBuiltDialect) {
        const st = b.requireLive(pod);
        st.init = true;
        st.unionFullInit = true;
        st.unionField = fieldName;
        b.assign(pod, `PodWord { ${fieldName}: ${valLocal} }`, [valLocal]);
        st.unionFullInit = true;
        st.unionField = fieldName;
      } else {
        b.assignUnionField(pod, fieldName, valLocal, [valLocal], true);
      }
    };
    if (initUnionField === 'as_u32') {
      writePod('as_u32', podSeed);
    } else if (initUnionField === 'as_i32') {
      const asI32 = b.scopedTemp(
        sc,
        'i32',
        isBuiltDialect ? `${podSeed} as i32` : `CastTransmute::<u32, i32>(${podSeed})`,
        [podSeed],
      );
      writePod('as_i32', asI32);
    } else if (initUnionField === 'as_bytes') {
      let asBytes;
      if (isBuiltDialect) {
        const sh8 = b.scopedTemp(sc, 'u32', `${podSeed} >> 8_u32`, [podSeed]);
        const sh16 = b.scopedTemp(sc, 'u32', `${podSeed} >> 16_u32`, [podSeed]);
        const sh24 = b.scopedTemp(sc, 'u32', `${podSeed} >> 24_u32`, [podSeed]);
        const y0 = b.scopedTemp(sc, 'u8', `${podSeed} as u8`, [podSeed]);
        const y1 = b.scopedTemp(sc, 'u8', `${sh8} as u8`, [sh8]);
        const y2 = b.scopedTemp(sc, 'u8', `${sh16} as u8`, [sh16]);
        const y3 = b.scopedTemp(sc, 'u8', `${sh24} as u8`, [sh24]);
        asBytes = b.scopedTemp(sc, '[u8; 4]', `[${y0}, ${y1}, ${y2}, ${y3}]`, [y0, y1, y2, y3]);
      } else {
        asBytes = b.scopedTemp(sc, '[u8; 4]', `CastTransmute::<u32, [u8; 4]>(${podSeed})`, [podSeed]);
      }
      writePod('as_bytes', asBytes);
    } else {
      let asHalves;
      if (isBuiltDialect) {
        const sh16 = b.scopedTemp(sc, 'u32', `${podSeed} >> 16_u32`, [podSeed]);
        const lo16 = b.scopedTemp(sc, 'u16', `${podSeed} as u16`, [podSeed]);
        const hi16 = b.scopedTemp(sc, 'u16', `${sh16} as u16`, [sh16]);
        asHalves = b.scopedTemp(sc, '[u16; 2]', `[${lo16}, ${hi16}]`, [lo16, hi16]);
      } else {
        asHalves = b.scopedTemp(sc, '[u16; 2]', `CastTransmute::<u32, [u16; 2]>(${podSeed})`, [podSeed]);
      }
      writePod('as_halves', asHalves);
    }

    let podTrans;
    if (isBuiltDialect) {
      podTrans = b.declare('pod_trans_built', 'u32');
      b.storageLive(podTrans);
      sc.push(podTrans);
      b.readUnionField(podTrans, pod, 'as_u32');
    } else {
      podTrans = b.scopedTemp(sc, 'u32', `CastTransmute::<PodWord, u32>(${pod})`, [pod]);
    }
    let podWordU32;
    if (readUnionField === 'as_u32') {
      const rd = b.declare('pod_rd_u32', 'u32');
      b.storageLive(rd);
      sc.push(rd);
      b.readUnionField(rd, pod, 'as_u32');
      podWordU32 = b.scopedTemp(sc, 'u32', `${rd} ^ ${podTrans}`, [rd, podTrans]);
    } else if (readUnionField === 'as_i32') {
      const rd = b.declare('pod_rd_i32', 'i32');
      b.storageLive(rd);
      sc.push(rd);
      b.readUnionField(rd, pod, 'as_i32');
      const rdU32 = b.scopedTemp(sc, 'u32', `${rd} as u32`, [rd]);
      podWordU32 = b.scopedTemp(sc, 'u32', `${rdU32} ^ ${podTrans}`, [rdU32, podTrans]);
    } else if (readUnionField === 'as_bytes') {
      const rd = b.declare('pod_rd_bytes', '[u8; 4]');
      b.storageLive(rd);
      sc.push(rd);
      b.readUnionField(rd, pod, 'as_bytes');
      const i0 = b.scopedTemp(sc, 'usize', '0_usize');
      const i3 = b.scopedTemp(sc, 'usize', '3_usize');
      const b0 = b.scopedTemp(sc, 'u8', `${rd}[${i0}]`, [rd, i0]);
      const b3 = b.scopedTemp(sc, 'u8', `${rd}[${i3}]`, [rd, i3]);
      const b0U32 = b.scopedTemp(sc, 'u32', `${b0} as u32`, [b0]);
      const b3U32 = b.scopedTemp(sc, 'u32', `${b3} as u32`, [b3]);
      const bx = b.scopedTemp(sc, 'u32', `${b0U32} ^ ${b3U32}`, [b0U32, b3U32]);
      podWordU32 = b.scopedTemp(sc, 'u32', `${bx} ^ ${podTrans}`, [bx, podTrans]);
    } else {
      const rd = b.declare('pod_rd_halves', '[u16; 2]');
      b.storageLive(rd);
      sc.push(rd);
      b.readUnionField(rd, pod, 'as_halves');
      const i0 = b.scopedTemp(sc, 'usize', '0_usize');
      const i1 = b.scopedTemp(sc, 'usize', '1_usize');
      const h0 = b.scopedTemp(sc, 'u16', `${rd}[${i0}]`, [rd, i0]);
      const h1 = b.scopedTemp(sc, 'u16', `${rd}[${i1}]`, [rd, i1]);
      const h0U32 = b.scopedTemp(sc, 'u32', `${h0} as u32`, [h0]);
      const h1U32 = b.scopedTemp(sc, 'u32', `${h1} as u32`, [h1]);
      const hx = b.scopedTemp(sc, 'u32', `${h0U32} ^ ${h1U32}`, [h0U32, h1U32]);
      podWordU32 = b.scopedTemp(sc, 'u32', `${hx} ^ ${podTrans}`, [hx, podTrans]);
    }
    const podMix = b.scopedTemp(sc, 'u64', `${podWordU32} as u64`, [podWordU32]);
    const accMul = b.scopedTemp(sc, 'u64', `${acc} * 17_u64`, [acc]);
    b.assign(acc, `${accMul} ^ ${podMix}`, [accMul, podMix]);
    b.endScope(sc);
  }
  const checkedSnap = b.snapshot();
  b.terminate('Goto(checked_block)');

  // Checked overflow tuple `Checked(a op evOut)`.
  b.startBlock('checked_block', checkedSnap);
  {
    const sc = [];
    const chkPair = b.scopedTemp(sc, '(i32, bool)', `Checked(a ${checkedOp} ${evOut})`, ['a', evOut]);
    const chkVal = b.scopedTemp(sc, 'i32', `${chkPair}.0`, [chkPair]);
    const chkOvf = b.scopedTemp(sc, 'bool', `${chkPair}.1`, [chkPair]);
    const chkU32 = b.scopedTemp(sc, 'u32', `${chkVal} as u32`, [chkVal]);
    const chkValU64 = b.scopedTemp(sc, 'u64', `${chkU32} as u64`, [chkU32]);
    const chkOvfU64 = b.scopedTemp(sc, 'u64', `${chkOvf} as u64`, [chkOvf]);
    const xored = b.scopedTemp(sc, 'u64', `${acc} ^ ${chkValU64}`, [acc, chkValU64]);
    b.assign(acc, `${xored} + ${chkOvfU64}`, [xored, chkOvfU64]);
    b.endScope(sc);
  }
  const ptrSnap = b.snapshot();
  b.terminate('Goto(ptr_block)');

  // Stacked/Tree-Borrows-clean raw pointers + Offset + safe indexing + CastUnsize + PtrMetadata.
  b.startBlock('ptr_block', ptrSnap);
  {
    const sc = [];
    const arr = b.declare('arr', '[i32; 4]');
    b.storageLive(arr);
    sc.push(arr);
    b.assign(arr, `[a, ${armVal}, ${evOut}, ${kXor}_i32]`, ['a', armVal, evOut]);

    const idxMod = b.scopedTemp(sc, 'u32', `b % 4_u32`, ['b']);
    const arrIdx = b.scopedTemp(sc, 'usize', `${idxMod} as usize`, [idxMod]);
    const arrElem = b.scopedTemp(sc, 'i32', `${arr}[${arrIdx}]`, [arr, arrIdx]);

    const rawArr = b.declare('raw_arr', '*mut [i32; 4]');
    const basePtr = b.declare('base_ptr', '*mut i32');
    const ptr1 = b.declare('ptr1', '*mut i32');
    const ptr2 = b.declare('ptr2', '*mut i32');
    const old1 = b.declare('old1', 'i32');
    const got2 = b.declare('got2', 'i32');
    b.storageLive(rawArr);
    b.storageLive(basePtr);
    b.storageLive(ptr1);
    b.storageLive(ptr2);
    b.storageLive(old1);
    b.storageLive(got2);
    sc.push(rawArr, basePtr, ptr1, ptr2, old1, got2);

    // Derive full-array provenance `*mut [i32; 4] -> *mut i32`, then Offset strictly in `0..4`.
    b.deriveArrayPtr(rawArr, arr, true);
    b.castArrayPtrToElem(basePtr, rawArr, '*mut [i32; 4]', '*mut i32');
    b.offsetElemPtr(ptr1, basePtr, `${ptrIdx1}_isize`);
    b.derefRead(old1, ptr1);
    const new1 = b.scopedTemp(sc, 'i32', `${old1} ^ ${arrElem}`, [old1, arrElem]);
    b.derefWrite(ptr1, new1, [new1]);
    b.offsetElemPtr(ptr2, basePtr, `${ptrIdx2}_isize`);
    b.derefRead(got2, ptr2);

    // Done with mutable raw pointer; take fresh const pointer -> CastUnsize -> PtrMetadata.
    const arrConst = b.declare('arr_const', '*const [i32; 4]');
    b.storageLive(arrConst);
    sc.push(arrConst);
    b.deriveArrayPtr(arrConst, arr, false);
    const slicePtr = b.scopedTemp(
      sc,
      '*const [i32]',
      `CastUnsize::<*const [i32; 4], *const [i32]>(${arrConst})`,
      [arrConst],
    );
    const sliceLen = b.scopedTemp(sc, 'usize', `PtrMetadata(${slicePtr})`, [slicePtr]);
    const sliceLenU32 = b.scopedTemp(sc, 'u32', `${sliceLen} as u32`, [sliceLen]);
    const sliceLenU64 = b.scopedTemp(sc, 'u64', `${sliceLenU32} as u64`, [sliceLenU32]);

    const ptrAdd = b.scopedTemp(sc, 'i32', `${old1} + ${got2}`, [old1, got2]);
    const ptrXor = b.scopedTemp(sc, 'i32', `${ptrAdd} ^ ${arrElem}`, [ptrAdd, arrElem]);
    const ptrU32 = b.scopedTemp(sc, 'u32', `${ptrXor} as u32`, [ptrXor]);
    const ptrU64 = b.scopedTemp(sc, 'u64', `${ptrU32} as u64`, [ptrU32]);
    const ptrCombo = b.scopedTemp(sc, 'u64', `${ptrU64} + ${sliceLenU64}`, [ptrU64, sliceLenU64]);
    const accMul = b.scopedTemp(sc, 'u64', `${acc} * 65599_u64`, [acc]);
    b.assign(acc, `${accMul} ^ ${ptrCombo}`, [accMul, ptrCombo]);
    b.endScope(sc);
  }
  const finSnap = b.snapshot();
  b.terminate('Goto(finish_block)');

  b.startBlock('finish_block', finSnap);
  b.storageDead(evOut);
  b.storageDead(armVal);
  b.assign('RET', acc, [acc]);
  b.storageDead(acc);
  b.terminate('Return()', ['RET']);

  return {
    code: b.emit(),
    features: [
      `trips=${tripCount}`,
      `union=${initUnionField}->${readUnionField}`,
      `checked=${checkedOp}`,
      `ptr=${ptrIdx1}/${ptrIdx2}`,
    ],
  };
}

/**
 * Generates the secondary `#[custom_mir(dialect = "built")]` helper (or runtime if `--dialect runtime`)
 * exercising `Checked(a + b / a - b / a * b)` overflow tuples, `Move`, `SwitchInt`, and
 * `StorageLive`/`StorageDead` through the full rustc MIR optimization pipeline.
 */
function buildSecondaryBuiltHelper(rng, dialectAttr, fnName) {
  const op1 = rng.pick(['+', '-', '*']);
  const op2 = rng.pick(['+', '-', '*']);
  const kBias = rng.int(1, 511);

  const b = new MirFnBuilder({
    name: fnName,
    attr: dialectAttr,
    params: [
      { name: 'x', ty: 'i32' },
      { name: 'y', ty: 'i32' },
      { name: 'u', ty: 'u32' },
    ],
    retTy: 'u64',
  });

  const p1 = b.declare('p1', '(i32, bool)');
  const p2 = b.declare('p2', '(u32, bool)');
  const v1 = b.declare('v1', 'i32');
  const o1 = b.declare('o1', 'bool');
  const v2 = b.declare('v2', 'u32');
  const o2 = b.declare('o2', 'bool');
  const movedV1 = b.declare('moved_v1', 'i32');
  const branchAcc = b.declare('branch_acc', 'u64');

  b.startBlock(null);
  b.storageLive(p1);
  b.storageLive(p2);
  b.storageLive(v1);
  b.storageLive(o1);
  b.storageLive(v2);
  b.storageLive(o2);
  b.storageLive(movedV1);
  b.storageLive(branchAcc);

  b.assign(p1, `Checked(x ${op1} y)`, ['x', 'y']);
  b.assign(v1, `${p1}.0`, [p1]);
  b.assign(o1, `${p1}.1`, [p1]);
  b.assign(p2, `Checked(u ${op2} ${kBias}_u32)`, ['u']);
  b.assign(v2, `${p2}.0`, [p2]);
  b.assign(o2, `${p2}.1`, [p2]);
  b.assign(movedV1, `Move(${v1})`, [v1]);

  const snap = b.snapshot();
  b.terminate(`match ${o1} {\n    true => ovf_yes,\n    _ => ovf_no,\n}`, [o1]);

  b.startBlock('ovf_yes', snap);
  {
    const sc = [];
    const mU32 = b.scopedTemp(sc, 'u32', `${movedV1} as u32`, [movedV1]);
    const mU64 = b.scopedTemp(sc, 'u64', `${mU32} as u64`, [mU32]);
    const sh = b.scopedTemp(sc, 'u64', `${mU64} << 1_u32`, [mU64]);
    b.assign(branchAcc, `${sh} ^ 0xa5a5_u64`, [sh]);
    b.endScope(sc);
  }
  b.terminate('Goto(join)');

  b.startBlock('ovf_no', snap);
  {
    const sc = [];
    const mU32 = b.scopedTemp(sc, 'u32', `${movedV1} as u32`, [movedV1]);
    const mU64 = b.scopedTemp(sc, 'u64', `${mU32} as u64`, [mU32]);
    b.assign(branchAcc, `${mU64} ^ 0x5a5a_u64`, [mU64]);
    b.endScope(sc);
  }
  const joinSnap = b.snapshot();
  b.terminate('Goto(join)');

  b.startBlock('join', joinSnap);
  {
    const sc = [];
    const v2U64 = b.scopedTemp(sc, 'u64', `${v2} as u64`, [v2]);
    const o1U64 = b.scopedTemp(sc, 'u64', `${o1} as u64`, [o1]);
    const o2U64 = b.scopedTemp(sc, 'u64', `${o2} as u64`, [o2]);
    const o1Sh = b.scopedTemp(sc, 'u64', `${o1U64} << 1_u32`, [o1U64]);
    const ovfBits = b.scopedTemp(sc, 'u64', `${o1Sh} | ${o2U64}`, [o1Sh, o2U64]);
    const ovfHi = b.scopedTemp(sc, 'u64', `${ovfBits} << 32_u32`, [ovfBits]);
    const accMul = b.scopedTemp(sc, 'u64', `${branchAcc} * 257_u64`, [branchAcc]);
    const accXor = b.scopedTemp(sc, 'u64', `${accMul} ^ ${v2U64}`, [accMul, v2U64]);
    b.assign('RET', `${accXor} ^ ${ovfHi}`, [accXor, ovfHi]);
    b.endScope(sc);
  }
  b.storageDead(branchAcc);
  b.storageDead(movedV1);
  b.storageDead(o2);
  b.storageDead(v2);
  b.storageDead(o1);
  b.storageDead(v1);
  b.storageDead(p2);
  b.storageDead(p1);
  b.terminate('Return()', ['RET']);

  return {
    code: b.emit(),
    features: [`built_checked=${op1}/${op2}`],
  };
}

function familyRng(seed, salt) {
  return new SplitMix64((BigInt(seed) * 0x1000003n + BigInt(salt)) & MASK64);
}

/**
 * Resolves which families run for `(seed, requestedFamily)`.
 * Every seed still executes the `#![feature(custom_mir)]` core kernels; when `--family all`,
 * `seed % 10` deterministically covers pure `core`, each single family, and pairwise combinations,
 * while cycling all 4 `rc` observer tiers (`rcfree`, `counted`, `weak_drop`, `dual_tier`).
 */
function resolveActiveFamilies(seed, family) {
  if (family === 'core') {
    return { active: [], rcModeHint: null };
  }
  if (family === 'rc') {
    return { active: ['rc'], rcModeHint: RC_MODES[seed % RC_MODES.length] };
  }
  if (family !== 'all') {
    return { active: [family], rcModeHint: null };
  }
  const rem = seed % 10;
  const decade = Math.floor(seed / 10);
  switch (rem) {
    case 0:
      return { active: [], rcModeHint: null };
    case 1:
      return { active: ['rc'], rcModeHint: RC_MODES[(decade * 2) % RC_MODES.length] };
    case 2:
      return { active: ['aliasing'], rcModeHint: null };
    case 3:
      return { active: ['unsize'], rcModeHint: null };
    case 4:
      return { active: ['traits'], rcModeHint: null };
    case 5:
      return { active: ['rc'], rcModeHint: RC_MODES[(decade * 2 + 1) % RC_MODES.length] };
    case 6:
      return { active: ['rc', 'aliasing'], rcModeHint: RC_MODES[(decade * 2 + 2) % RC_MODES.length] };
    case 7:
      return { active: ['unsize', 'aliasing'], rcModeHint: null };
    case 8:
      return { active: ['rc', 'traits'], rcModeHint: RC_MODES[(decade * 2 + 3) % RC_MODES.length] };
    default:
      return { active: ['unsize', 'traits'], rcModeHint: null };
  }
}

/**
 * Family 1 (`rc`): `Rc`/`Arc`/`Weak`, `make_mut` detachment, `strong_count`/`weak_count`/`ptr::eq`
 * and custom `Drop` order toggles. Works across all profiles including `panic=abort` (no `catch_unwind`).
 */
function buildRcFamily(rng, rcModeHint) {
  const mode = rcModeHint ?? rng.pick(RC_MODES);
  const arrLen = rng.int(2, 4);
  const loops = rng.int(2, 4);
  const k1 = rng.int(3, 97);
  const k2 = rng.int(11, 251);
  const k3 = rng.int(5, 61);
  const earlyMask = rng.int(0, 1);

  const isRcFree = mode === 'rcfree';
  const useMakeMut = !isRcFree;
  const useWeak = mode === 'weak_drop' || mode === 'dual_tier';
  const useCustomDrop =
    mode === 'weak_drop' || mode === 'dual_tier' || (mode === 'counted' && rng.bool(1, 2));
  const useStrongCount = !isRcFree && (mode === 'dual_tier' || rng.bool(3, 4));
  const usePtrEq = !isRcFree && (mode === 'dual_tier' || rng.bool(3, 4));
  const hasPlainLeaf = mode === 'rcfree' || mode === 'dual_tier';
  const hasTracked = !isRcFree;

  const initArr = (baseExpr) =>
    `[${Array.from({ length: arrLen }, (_, i) => `${baseExpr}.wrapping_add(${i * 7 + k1}_u32)`).join(', ')}]`;

  const useRawAsPtr = useWeak && usePtrEq;
  const imports = [
    '    use std::hint::black_box;',
    '    use std::mem;',
    '    use std::rc::Rc;',
    '    use std::sync::Arc;',
  ];
  if (useWeak) {
    imports.push('    use std::rc::Weak as RcWeak;');
    imports.push('    use std::sync::Weak as ArcWeak;');
  }
  if (useRawAsPtr) {
    imports.push('    use std::ptr;');
  }
  if (useCustomDrop) {
    imports.push('    use std::cell::Cell;');
    imports.push('    use core::sync::atomic::{AtomicU32, Ordering};');
  }

  const parts = [];
  parts.push(`mod fam_rc {
${imports.join('\n')}

    #[inline(always)]
    fn mix(h: u64, v: u64) -> u64 {
        h.wrapping_mul(0x100000001b3_u64) ^ v
    }`);

  if (hasPlainLeaf) {
    parts.push(`
    #[derive(Clone)]
    struct PlainLeaf {
        x: i32,
        y: u32,
        arr: [u32; ${arrLen}],
    }

    struct PlainHolder {
        primary: Rc<PlainLeaf>,
        backup: Rc<PlainLeaf>,
        shared_arc: Arc<PlainLeaf>,
    }

    #[inline(never)]
    fn plain_early_ret(r: Rc<PlainLeaf>, ar: Arc<PlainLeaf>, flag: bool) -> u64 {
        let c1 = Rc::clone(&r);
        let c2 = Arc::clone(&ar);
        let k = super::mir_kernel_primary(c1.x, c2.y, flag);
        if ((c1.x & 1) == ${earlyMask}) == flag {
            return mix(k, (c1.arr[0] as u64) ^ ((c2.arr[${arrLen - 1}] as u64) << 16));
        }
        let c3 = Rc::clone(&c1);
        let h2 = super::mir_helper_checked(c3.x, c2.x, c3.y);
        mix(mix(k, h2), (c3.arr[${arrLen - 1}] as u64) ^ (c2.y as u64))
    }

    #[inline(never)]
    fn run_plain(a: i32, b: u32, flag: bool) -> u64 {
        let mut h: u64 = 0x517cc1b727220a95_u64;
        let l1 = Rc::new(PlainLeaf {
            x: black_box(a),
            y: black_box(b),
            arr: ${initArr('b')},
        });
        let a1 = Arc::new(PlainLeaf {
            x: black_box(a.wrapping_add(${k2})),
            y: black_box(b ^ ${k3}_u32),
            arr: ${initArr(`b.wrapping_add(${k2}_u32)`)},
        });
        let mut holder = PlainHolder {
            primary: Rc::clone(&l1),
            backup: l1,
            shared_arc: Arc::clone(&a1),
        };
        let mut rc_ring: Vec<Rc<PlainLeaf>> = vec![Rc::clone(&holder.primary), Rc::clone(&holder.backup)];
        let mut arc_ring: Vec<Arc<PlainLeaf>> = vec![Arc::clone(&holder.shared_arc), a1];
        let mut step: u32 = 0;
        while step < ${loops}_u32 {
            let m1 = super::mir_kernel_primary(holder.primary.x, holder.shared_arc.y, (step & 1) == 0);
            let fresh_rc = Rc::new(PlainLeaf {
                x: holder.primary.x.wrapping_add(m1 as i32),
                y: holder.primary.y.wrapping_add(step.wrapping_mul(13_u32)),
                arr: ${initArr('(m1 as u32)')},
            });
            let prev_rc = mem::replace(&mut holder.primary, fresh_rc);
            mem::swap(&mut holder.primary, &mut holder.backup);
            let fresh_arc = Arc::new(PlainLeaf {
                x: holder.shared_arc.x ^ (m1 as i32),
                y: holder.shared_arc.y.wrapping_add(${k1}_u32),
                arr: ${initArr('holder.backup.y')},
            });
            let prev_arc = mem::replace(&mut holder.shared_arc, fresh_arc);
            rc_ring.truncate(1);
            rc_ring.push(prev_rc);
            rc_ring.push(Rc::clone(&holder.primary));
            arc_ring.truncate(1);
            arc_ring.push(prev_arc);
            arc_ring.push(Arc::clone(&holder.shared_arc));
            h = mix(h, plain_early_ret(Rc::clone(&rc_ring[1]), Arc::clone(&arc_ring[1]), flag ^ ((step & 1) != 0)));
            let tail_rc = rc_ring.pop().unwrap();
            let tail_arc = arc_ring.pop().unwrap();
            h = mix(h, (tail_rc.x as u32 as u64) ^ ((tail_arc.y as u64) << 17) ^ (rc_ring.len() as u64));
            step += 1;
        }
        let nested = Rc::new(holder);
        let nested2 = Rc::clone(&nested);
        h = mix(h, (nested.primary.x as u32 as u64) ^ (nested2.shared_arc.arr[0] as u64));
        drop(nested2);
        h = mix(h, (nested.backup.y as u64) ^ (nested.primary.arr[${arrLen - 1}] as u64));
        drop(nested);
        h
    }`);
  }

  if (hasTracked) {
    const rcLifetime = useCustomDrop ? "<'a>" : '';
    const rcAnonLifetime = useCustomDrop ? "<'_>" : '';
    const rcLogField = useCustomDrop ? '\n        log: &\'a Cell<u64>,' : '';
    const arcLogField = useCustomDrop ? '\n        log: &\'a AtomicU32,' : '';
    const rcLogInit = useCustomDrop ? ',\n            log: rc_log,' : '';
    const arcLogInit = useCustomDrop ? ',\n            log: arc_log,' : '';
    const rcDropImpl = useCustomDrop
      ? `
    impl Drop for RcNode<'_> {
        fn drop(&mut self) {
            let prev = self.log.get();
            let entry = ((self.id as u64) << 32) ^ (self.x as u32 as u64) ^ (self.vals[0] as u64);
            self.log.set(prev.wrapping_mul(131_u64).wrapping_add(entry).wrapping_add(1_u64));
        }
    }

    impl Drop for ArcNode<'_> {
        fn drop(&mut self) {
            let prev = self.log.load(Ordering::Relaxed);
            let next = prev
                .wrapping_mul(131_u32)
                .wrapping_add(self.id)
                .wrapping_add(self.x as u32)
                .wrapping_add(self.vals[0])
                .wrapping_add(1_u32);
            self.log.store(next, Ordering::Relaxed);
        }
    }`
      : '';

    const rcStrongCheck = (expr) =>
      useStrongCount ? `h = mix(h, Rc::strong_count(&${expr}) as u64);` : '';
    const arcStrongCheck = (expr) =>
      useStrongCount ? `h = mix(h, Arc::strong_count(&${expr}) as u64);` : '';
    const rcPtrEqCheck = (aExpr, bExpr) =>
      usePtrEq ? `h = mix(h, u64::from(Rc::ptr_eq(&${aExpr}, &${bExpr})));` : '';
    const arcPtrEqCheck = (aExpr, bExpr) =>
      usePtrEq ? `h = mix(h, u64::from(Arc::ptr_eq(&${aExpr}, &${bExpr})));` : '';

    const weakBlock = useWeak
      ? `
            // Weak upgrade before & after last strong drop, plus make_mut weak detachment.
            let mut wr = Rc::new(RcNode {
                id: 30,
                x: black_box(a.wrapping_add(${k3})),
                vals: ${initArr('b.wrapping_add(5_u32)')}${rcLogInit}
            });
            let wr_clone = Rc::clone(&wr);
            let w1: RcWeak<RcNode${rcAnonLifetime}> = Rc::downgrade(&wr);
            h = mix(h, Rc::weak_count(&wr) as u64);
            h = mix(h, w1.strong_count() as u64);
            h = mix(h, w1.weak_count() as u64);
            if let Some(up) = w1.upgrade() {
                let km = super::mir_kernel_primary(up.x, up.vals[0], flag);
                h = mix(h, km ^ (up.id as u64));
            }
            drop(wr_clone);
            h = mix(h, u64::from(w1.upgrade().is_some()));
            ${usePtrEq ? 'let before_wr_ptr = Rc::as_ptr(&wr);' : ''}
            {
                // strong == 1, weak == 1 => make_mut MUST detach to a fresh allocation!
                let m = Rc::make_mut(&mut wr);
                m.id = m.id.wrapping_add(1);
                m.x = m.x.wrapping_add(${k1});
                m.vals[${arrLen - 1}] ^= ${k2}_u32;
            }
            h = mix(h, u64::from(w1.upgrade().is_none()));
            h = mix(h, w1.strong_count() as u64);
            h = mix(h, Rc::weak_count(&wr) as u64);
            ${usePtrEq ? 'h = mix(h, u64::from(!ptr::eq(before_wr_ptr, Rc::as_ptr(&wr))));' : ''}
            drop(w1);
            let w2 = Rc::downgrade(&wr);
            h = mix(h, u64::from(w2.upgrade().is_some()));
            drop(wr);
            h = mix(h, u64::from(w2.upgrade().is_none()));
            h = mix(h, w2.strong_count() as u64);
            h = mix(h, w2.weak_count() as u64);
            drop(w2);

            // Arc weak upgrade + make_mut weak detachment.
            let mut wa_strong = Arc::new(ArcNode {
                id: 40,
                x: black_box(a ^ ${k2}),
                vals: ${initArr('b.wrapping_add(9_u32)')}${arcLogInit}
            });
            let wa1: ArcWeak<ArcNode${rcAnonLifetime}> = Arc::downgrade(&wa_strong);
            h = mix(h, Arc::weak_count(&wa_strong) as u64);
            h = mix(h, u64::from(wa1.upgrade().is_some()));
            ${usePtrEq ? 'let before_wa_ptr = Arc::as_ptr(&wa_strong);' : ''}
            {
                let m = Arc::make_mut(&mut wa_strong);
                m.id = m.id.wrapping_add(2);
                m.x = m.x.wrapping_sub(${k3});
                m.vals[0] = m.vals[0].wrapping_add(${k1}_u32);
            }
            h = mix(h, u64::from(wa1.upgrade().is_none()));
            h = mix(h, Arc::weak_count(&wa_strong) as u64);
            ${usePtrEq ? 'h = mix(h, u64::from(!ptr::eq(before_wa_ptr, Arc::as_ptr(&wa_strong))));' : ''}
            drop(wa1);
            let wa2 = Arc::downgrade(&wa_strong);
            h = mix(h, u64::from(wa2.upgrade().is_some()));
            drop(wa_strong);
            h = mix(h, u64::from(wa2.upgrade().is_none()));
            drop(wa2);

            // Rc::new_cyclic + Arc::new_cyclic.
            ${usePtrEq ? 'let mut cyc_rc_ptr = ptr::null();' : ''}
            let cyc_rc: Rc<RcNode${rcAnonLifetime}> = Rc::new_cyclic(|me| {
                ${usePtrEq ? 'cyc_rc_ptr = me.as_ptr();' : ''}
                let sc0 = me.strong_count() as i32;
                let up0 = i32::from(me.upgrade().is_some());
                RcNode {
                    id: 50,
                    x: a.wrapping_add(sc0).wrapping_add(up0),
                    vals: ${initArr('b')}${rcLogInit}
                }
            });
            ${usePtrEq ? 'h = mix(h, u64::from(ptr::eq(cyc_rc_ptr, Rc::as_ptr(&cyc_rc))));' : ''}
            let cyc_w = Rc::downgrade(&cyc_rc);
            h = mix(h, u64::from(cyc_w.upgrade().is_some()));
            drop(cyc_rc);
            h = mix(h, u64::from(cyc_w.upgrade().is_none()));

            ${usePtrEq ? 'let mut cyc_arc_ptr = ptr::null();' : ''}
            let cyc_arc: Arc<ArcNode${rcAnonLifetime}> = Arc::new_cyclic(|me| {
                ${usePtrEq ? 'cyc_arc_ptr = me.as_ptr();' : ''}
                ArcNode {
                    id: 60,
                    x: a.wrapping_add(me.strong_count() as i32),
                    vals: ${initArr('b.wrapping_add(1_u32)')}${arcLogInit}
                }
            });
            ${usePtrEq ? 'h = mix(h, u64::from(ptr::eq(cyc_arc_ptr, Arc::as_ptr(&cyc_arc))));' : ''}
            drop(cyc_arc);`
      : '';

    parts.push(`
    #[derive(Clone)]
    struct RcNode${rcLifetime} {
        id: u32,
        x: i32,
        vals: [u32; ${arrLen}],${rcLogField}
    }

    #[derive(Clone)]
    struct ArcNode${rcLifetime} {
        id: u32,
        x: i32,
        vals: [u32; ${arrLen}],${arcLogField}
    }
${rcDropImpl}

    #[inline(never)]
    fn early_cleanup${rcLifetime}(r: Rc<RcNode${rcLifetime}>, ar: Arc<ArcNode${rcLifetime}>, trigger: bool) -> u64 {
        let mut h: u64 = 0x9e3779b97f4a7c15_u64;
        let mut local_r = Rc::clone(&r);
        let mut local_a = Arc::clone(&ar);
        ${rcStrongCheck('local_r')}
        ${arcStrongCheck('local_a')}
        if trigger {
            let m = Rc::make_mut(&mut local_r);
            m.id = m.id.wrapping_add(100);
            m.x = m.x.wrapping_add(${k1});
            h = mix(h, super::mir_kernel_primary(m.x, m.vals[0], true));
            return h;
        }
        let ma = Arc::make_mut(&mut local_a);
        ma.id = ma.id.wrapping_add(200);
        ma.x = ma.x.wrapping_sub(${k2});
        h = mix(h, super::mir_helper_checked(local_r.x, ma.x, ma.vals[0]));
        h
    }

    #[inline(never)]
    fn run_tracked(a: i32, b: u32, flag: bool) -> u64 {
        let mut h: u64 = 0x243f6a8885a308d3_u64;
        ${useCustomDrop ? 'let rc_log_cell = Cell::new(0_u64);\n        let rc_log = &rc_log_cell;\n        let arc_log_atom = AtomicU32::new(0_u32);\n        let arc_log = &arc_log_atom;' : ''}
        {
            // Rc shared make_mut detachment + unique in-place make_mut + get_mut + try_unwrap.
            let mut r1 = Rc::new(RcNode {
                id: 1,
                x: black_box(a),
                vals: ${initArr('b')}${rcLogInit}
            });
            let mut r2 = Rc::clone(&r1);
            ${rcStrongCheck('r1')}
            ${rcPtrEqCheck('r1', 'r2')}
            h = mix(h, u64::from(Rc::get_mut(&mut r1).is_none()));
            {
                let m = Rc::make_mut(&mut r1);
                m.id = 2;
                m.x = m.x.wrapping_add(${k1});
                m.vals[0] = m.vals[0].wrapping_add(17_u32);
            }
            ${rcPtrEqCheck('r1', 'r2')}
            ${rcStrongCheck('r1')}
            ${rcStrongCheck('r2')}
            h = mix(h, (r1.x as u32 as u64) ^ ((r2.x as u32 as u64) << 16));

            // Unique make_mut mutates in place (same pointer when strong==1, weak==0).
            ${useRawAsPtr ? 'let before_unique_rc = Rc::as_ptr(&r1);' : ''}
            {
                let m = Rc::make_mut(&mut r1);
                m.x = m.x.wrapping_mul(3).wrapping_add(${k3});
            }
            ${useRawAsPtr ? 'h = mix(h, u64::from(ptr::eq(before_unique_rc, Rc::as_ptr(&r1))));' : ''}
            if let Some(m) = Rc::get_mut(&mut r1) {
                m.vals[${arrLen - 1}] ^= ${k2}_u32;
                h = mix(h, super::mir_kernel_primary(m.x, m.vals[${arrLen - 1}], flag));
            }
            let r1_dup = Rc::clone(&r1);
            let r1_back = match Rc::try_unwrap(r1_dup) {
                Ok(_) => unreachable!(),
                Err(rc) => rc,
            };
            drop(r1_back);
            let unwrapped_r1 = match Rc::try_unwrap(r1) {
                Ok(v) => v,
                Err(_) => unreachable!(),
            };
            h = mix(h, (unwrapped_r1.x as u32 as u64) ^ (unwrapped_r1.vals[0] as u64));
            drop(unwrapped_r1);

            // Arc shared make_mut detachment + unique in-place make_mut + get_mut + try_unwrap.
            let mut a1 = Arc::new(ArcNode {
                id: 10,
                x: black_box(a.wrapping_sub(${k2})),
                vals: ${initArr('b ^ 0x55_u32')}${arcLogInit}
            });
            let a2 = Arc::clone(&a1);
            ${arcStrongCheck('a1')}
            ${arcPtrEqCheck('a1', 'a2')}
            h = mix(h, u64::from(Arc::get_mut(&mut a1).is_none()));
            {
                let m = Arc::make_mut(&mut a1);
                m.id = 11;
                m.x = m.x.wrapping_sub(${k3});
                m.vals[0] ^= 0x33_u32;
            }
            ${arcPtrEqCheck('a1', 'a2')}
            ${arcStrongCheck('a1')}
            ${arcStrongCheck('a2')}
            ${useRawAsPtr ? 'let before_unique_arc = Arc::as_ptr(&a1);' : ''}
            {
                let m = Arc::make_mut(&mut a1);
                m.x = m.x.wrapping_add(${k1});
            }
            ${useRawAsPtr ? 'h = mix(h, u64::from(ptr::eq(before_unique_arc, Arc::as_ptr(&a1))));' : ''}
            if let Some(m) = Arc::get_mut(&mut a1) {
                m.vals[0] = m.vals[0].wrapping_add(3_u32);
            }
            let prev_r2 = mem::replace(&mut r2, Rc::new(RcNode {
                id: 20,
                x: a1.x,
                vals: a1.vals${rcLogInit}
            }));
            h = mix(h, early_cleanup(Rc::clone(&r2), Arc::clone(&a1), flag));
            h = mix(h, early_cleanup(prev_r2, Arc::clone(&a2), !flag));

            let a1_dup = Arc::clone(&a1);
            let a1_back = match Arc::try_unwrap(a1_dup) {
                Ok(_) => unreachable!(),
                Err(arc) => arc,
            };
            drop(a1_back);
            let unw_a1 = match Arc::try_unwrap(a1) {
                Ok(v) => v,
                Err(_) => unreachable!(),
            };
            h = mix(h, (unw_a1.x as u32 as u64) ^ (a2.x as u32 as u64));
            drop(unw_a1);
            drop(a2);
            drop(r2);
${weakBlock}
        }
        ${useCustomDrop ? 'h = mix(h, rc_log_cell.get());\n        h = mix(h, arc_log_atom.load(Ordering::Relaxed) as u64);' : ''}
        h
    }`);
  }

  let runBody;
  if (mode === 'rcfree') {
    runBody = '        run_plain(a, b, flag)';
  } else if (mode === 'dual_tier') {
    runBody = `        let p = run_plain(a, b, flag);
        let t = run_tracked(a ^ (p as i32), b.wrapping_add(p as u32), !flag);
        mix(p, t)`;
  } else {
    runBody = '        run_tracked(a, b, flag)';
  }

  parts.push(`
    pub fn run(a: i32, b: u32, flag: bool) -> u64 {
${runBody}
    }
}`);

  const obsTags = [
    useMakeMut ? 'makemut' : 'nomakemut',
    useStrongCount ? 'sc' : 'nosc',
    useWeak ? 'weak' : 'noweak',
    usePtrEq ? 'ptreq' : 'noptreq',
    useCustomDrop ? 'drop' : 'nodrop',
  ].join(',');

  return {
    code: parts.join('\n'),
    features: [`rc=${mode}(${obsTags})`],
  };
}

/**
 * Family 2 (`aliasing`): indirect / aliasing writes between two reads of the same
 * `Vec`/struct/enum/slice (`Cell`, `RefCell`, closures, `mem::replace`/`mem::swap`,
 * Stacked/Tree-Borrows-clean raw pointers, `Vec::retain`/`drain`/`truncate`+`push`),
 * interleaved with custom-MIR kernel calls.
 */
function buildAliasingFamily(rng) {
  const k1 = rng.int(5, 89);
  const k2 = rng.int(13, 197);
  const k3 = rng.int(3, 53);
  const loopTrips = rng.int(2, 4);
  const vecInitLen = rng.int(5, 8);
  const rawIdx1 = rng.int(0, 3);
  const rawIdx2 = (rawIdx1 + rng.int(1, 3)) % 4;
  const keepBit = rng.int(0, 1);

  const vecElems = Array.from(
    { length: vecInitLen },
    (_, i) => `a.wrapping_add(${(i + 1) * k1}) ^ ${i * k2 + k3}_i32`,
  ).join(', ');

  const code = `mod fam_aliasing {
    use core::ptr::addr_of_mut;
    use std::cell::{Cell, RefCell};
    use std::hint::black_box;
    use std::mem;

    #[inline(always)]
    fn mix(h: u64, v: u64) -> u64 {
        h.wrapping_mul(0x100000001b3_u64) ^ v
    }

    struct CellPair {
        x: Cell<i32>,
        y: Cell<u32>,
        flag: Cell<bool>,
    }

    #[inline(never)]
    fn cell_alias_between_reads(a: &CellPair, b: &CellPair, delta: i32) -> u64 {
        let x1 = a.x.get();
        let y1 = a.y.get();
        let f1 = a.flag.get();
        let mir_v = super::mir_kernel_primary(x1, y1, f1);
        b.x.set(x1.wrapping_add(delta) ^ (mir_v as i32));
        let prev_y = b.y.replace(y1.wrapping_mul(3_u32).wrapping_add(${k2}_u32));
        b.flag.set(!f1);
        let x2 = a.x.get();
        let y2 = a.y.get();
        let f2 = a.flag.get();
        let mut h = mix(mir_v, (x1 as u32 as u64) ^ ((x2 as u32 as u64) << 16));
        h = mix(h, (y1 as u64) ^ ((prev_y as u64) << 8) ^ ((y2 as u64) << 24));
        mix(h, (u64::from(f1) << 1) | u64::from(f2))
    }

    enum HolderState {
        Empty,
        Single(i32),
        Pair(i32, u32),
        List(Vec<i32>),
    }

    fn state_sig(s: &HolderState) -> u64 {
        match s {
            HolderState::Empty => 0x11_u64,
            HolderState::Single(v) => 0x22_u64 ^ ((*v as u32 as u64) << 8),
            HolderState::Pair(v, u) => 0x33_u64 ^ ((*v as u32 as u64) << 8) ^ ((*u as u64) << 32),
            HolderState::List(vs) => {
                let sum = vs.iter().copied().fold(0_i32, i32::wrapping_add);
                0x44_u64 ^ ((vs.len() as u64) << 8) ^ ((sum as u32 as u64) << 24)
            }
        }
    }

    struct RefHolder {
        items: Vec<i32>,
        sum: i32,
        state: HolderState,
    }

    #[inline(never)]
    fn mutate_refcell(cell: &RefCell<RefHolder>, k: i32, step: u32) -> u64 {
        let mut g = cell.borrow_mut();
        let m = super::mir_helper_checked(g.sum, k, step.wrapping_add(g.items.len() as u32));
        g.items.retain(|v| (*v & 1) == ${keepBit} || *v == k);
        if g.items.len() > 2 {
            let drain_end = (g.items.len() / 2).min(2);
            let drained: i32 = g.items.drain(0..drain_end).fold(0_i32, i32::wrapping_add);
            g.sum = g.sum.wrapping_add(drained);
        }
        g.items.truncate(2);
        g.items.push(k.wrapping_add(m as i32));
        g.items.push((m >> 16) as i32);
        g.sum = g.sum.wrapping_add(g.items[0]).wrapping_add(g.items.len() as i32);
        g.state = match step & 3 {
            0 => HolderState::Single(g.sum),
            1 => HolderState::Pair(g.sum, g.items.len() as u32),
            2 => HolderState::List(vec![g.items[0], k, g.sum]),
            _ => HolderState::Empty,
        };
        m
    }

    #[inline(never)]
    fn refcell_between_reads(a: &RefCell<RefHolder>, b: &RefCell<RefHolder>, k: i32) -> u64 {
        let mut h: u64 = 0x3c6ef372fe94f82b_u64;
        let mut step: u32 = 0;
        while step < ${loopTrips}_u32 {
            let (len1, head1, sum1, sig1) = {
                let r = a.borrow();
                (r.items.len() as u32, r.items[0], r.sum, state_sig(&r.state))
            };
            let mv = mutate_refcell(b, k.wrapping_add((step as i32).wrapping_mul(${k1})), step);
            let (len2, head2, tail2, sum2, sig2) = {
                let r = a.borrow();
                (
                    r.items.len() as u32,
                    r.items[0],
                    r.items[r.items.len() - 1],
                    r.sum,
                    state_sig(&r.state),
                )
            };
            h = mix(h, mv ^ (len1 as u64) ^ ((len2 as u64) << 16));
            h = mix(h, (head1 as u32 as u64) ^ ((head2 as u32 as u64) << 16) ^ ((tail2 as u32 as u64) << 32));
            h = mix(h, (sum1 as u32 as u64) ^ ((sum2 as u32 as u64) << 20) ^ sig1 ^ sig2.rotate_left(7));
            step += 1;
        }
        h
    }

    #[inline(never)]
    fn invoke_dyn_mut(f: &mut dyn FnMut(i32) -> i32, x: i32) -> i32 {
        f(x)
    }

    #[inline(never)]
    fn closure_between_reads(a: i32, b: u32) -> u64 {
        let mut buf: Vec<i32> = vec![${vecElems}];
        let mut state = HolderState::Pair(a, b);
        let mut acc: i32 = a;
        let mut h: u64 = 0xa54ff53a5f1d36f1_u64;
        let mut step: u32 = 0;
        while step < ${loopTrips}_u32 {
            let len1 = buf.len() as u32;
            let first1 = buf[0];
            let sig1 = state_sig(&state);
            let acc1 = acc;
            let out = {
                let mut cb = |arg: i32| -> i32 {
                    let km = super::mir_kernel_primary(acc, buf.len() as u32, (arg & 1) != 0);
                    buf.retain(|v| (*v & 1) == ((arg & 1) ^ ${keepBit}));
                    buf.push(arg.wrapping_add(km as i32));
                    buf.push(acc ^ ${k2});
                    acc = acc.wrapping_add(buf[0]).wrapping_add(buf.len() as i32);
                    state = if (buf.len() & 1) == 0 {
                        HolderState::Single(acc)
                    } else {
                        HolderState::Pair(acc, buf.len() as u32)
                    };
                    acc
                };
                invoke_dyn_mut(&mut cb, a.wrapping_add((step as i32).wrapping_mul(${k3})))
            };
            let len2 = buf.len() as u32;
            let last2 = buf[buf.len() - 1];
            let sig2 = state_sig(&state);
            let acc2 = acc;
            h = mix(h, (len1 as u64) ^ ((len2 as u64) << 16) ^ ((out as u32 as u64) << 32));
            h = mix(h, (first1 as u32 as u64) ^ ((last2 as u32 as u64) << 16));
            h = mix(h, (acc1 as u32 as u64) ^ ((acc2 as u32 as u64) << 24) ^ sig1 ^ sig2);
            step += 1;
        }
        h
    }

    struct SwapObj {
        tag: HolderState,
        vec: Vec<i32>,
        val: i32,
    }

    #[inline(never)]
    fn indirect_swap_replace(x: &mut SwapObj, y: &mut SwapObj, k: i32) -> u64 {
        mem::swap(x, y);
        let old_tag = mem::replace(&mut x.tag, HolderState::Pair(k, x.vec.len() as u32));
        let old_vec = mem::replace(&mut y.vec, vec![k, k.wrapping_add(${k1}), x.val]);
        let km = super::mir_helper_checked(x.val, y.val, old_vec.len() as u32);
        x.val = x.val.wrapping_add(old_vec[0]).wrapping_add(km as i32);
        mix(km, state_sig(&old_tag) ^ (old_vec.len() as u64))
    }

    #[inline(never)]
    fn swap_replace_between_reads(a: i32, b: u32) -> u64 {
        let mut o1 = SwapObj {
            tag: HolderState::Single(a),
            vec: vec![a, a.wrapping_add(${k1}), b as i32],
            val: a,
        };
        let mut o2 = SwapObj {
            tag: HolderState::List(vec![b as i32, ${k2}]),
            vec: vec![${k3}, a ^ ${k2}],
            val: b as i32,
        };
        let r1 = mix(
            (o1.val as u32 as u64) ^ ((o1.vec.len() as u64) << 16) ^ ((o1.vec[0] as u32 as u64) << 32),
            state_sig(&o1.tag),
        );
        let mid = indirect_swap_replace(&mut o1, &mut o2, a.wrapping_add(${k3}));
        let r2 = mix(
            (o1.val as u32 as u64) ^ ((o1.vec.len() as u64) << 16) ^ ((o1.vec[0] as u32 as u64) << 32),
            state_sig(&o1.tag) ^ state_sig(&o2.tag).rotate_left(11),
        );
        let r3 = (o2.val as u32 as u64) ^ ((o2.vec.len() as u64) << 8) ^ ((o2.vec[0] as u32 as u64) << 24);
        mix(mix(r1, mid), mix(r2, r3))
    }

    #[repr(C)]
    struct RawRec {
        x: i32,
        y: i32,
        tag: u8,
    }

    #[inline(never)]
    fn raw_write_elem(p: *mut i32, idx: usize, v: i32) {
        unsafe {
            *p.add(idx) = v;
        }
    }

    #[inline(never)]
    fn raw_mutate_rec(rp: *mut RawRec, delta: i32) {
        unsafe {
            (*rp).x = (*rp).x.wrapping_add(delta);
            (*rp).y = (*rp).y ^ delta.wrapping_mul(3);
            (*rp).tag = (*rp).tag.wrapping_add(1);
        }
    }

    #[inline(never)]
    fn raw_ptr_between_reads(a: i32, b: u32) -> u64 {
        let mut h: u64 = 0x510e527fade682d1_u64;
        // 1. Array raw pointer derived from addr_of_mut!(arr).
        let mut arr: [i32; 4] = [a, a.wrapping_add(${k1}), b as i32, (b as i32) ^ ${k2}];
        let p_arr = addr_of_mut!(arr).cast::<i32>();
        let a_before = unsafe { *p_arr.add(${rawIdx1}) };
        let km = super::mir_kernel_primary(a_before, b, (b & 1) != 0);
        raw_write_elem(p_arr, ${rawIdx1}, a_before ^ (km as i32));
        raw_write_elem(p_arr, ${rawIdx2}, (km >> 16) as i32);
        let a_after1 = unsafe { *p_arr.add(${rawIdx1}) };
        let a_after2 = unsafe { *p_arr.add(${rawIdx2}) };
        h = mix(h, (a_before as u32 as u64) ^ ((a_after1 as u32 as u64) << 16) ^ ((a_after2 as u32 as u64) << 32));
        h = mix(h, (arr[${rawIdx1}] as u32 as u64) ^ ((arr[${rawIdx2}] as u32 as u64) << 16));

        // 2. Struct raw pointer derived from addr_of_mut!(rec).
        let mut rec = RawRec { x: a, y: b as i32, tag: 3 };
        let rp = addr_of_mut!(rec);
        let (rx1, ry1, rt1) = unsafe { ((*rp).x, (*rp).y, (*rp).tag) };
        raw_mutate_rec(rp, a_after1.wrapping_add(${k3}));
        let (rx2, ry2, rt2) = unsafe { ((*rp).x, (*rp).y, (*rp).tag) };
        h = mix(h, (rx1 as u32 as u64) ^ ((rx2 as u32 as u64) << 16) ^ ((rt1 as u64) << 48) ^ ((rt2 as u64) << 56));
        h = mix(h, (ry1 as u32 as u64) ^ ((ry2 as u32 as u64) << 16));

        // 3. Vec raw pointer (read len before taking as_mut_ptr; no Vec borrow during raw access).
        let mut v: Vec<i32> = vec![a, a.wrapping_add(11), b as i32, ${k2}];
        let n = v.len();
        let vp = v.as_mut_ptr();
        let vi = (b as usize) % n;
        let v_before = unsafe { *vp.add(vi) };
        raw_write_elem(vp, vi, v_before.wrapping_add(rx2));
        let v_after = unsafe { *vp.add(vi) };
        h = mix(h, (v_before as u32 as u64) ^ ((v_after as u32 as u64) << 16));
        mix(h, (v[vi] as u32 as u64) ^ ((v.len() as u64) << 32))
    }

    #[inline(never)]
    fn vec_guard_loop_between_reads(a: i32, b: u32) -> u64 {
        let mut v: Vec<i32> = vec![${vecElems}];
        let len1 = v.len() as u32;
        let first1 = v[0];
        let last1 = v[v.len() - 1];
        let mut h = mix(
            (len1 as u64) ^ ((first1 as u32 as u64) << 16),
            last1 as u32 as u64,
        );
        let mut step: usize = 0;
        while step < ${loopTrips} {
            // Cold potential-panic edge & checked indexing between Vec reads and mutations.
            if black_box(false) {
                panic!("unreachable aliasing guard");
            }
            let cur = v[step % v.len()];
            let km = super::mir_helper_checked(cur, a, b.wrapping_add(step as u32));
            v.retain(|x| (*x & 1) == ${keepBit});
            if v.len() > 2 {
                let d = (v.len() / 2).min(2);
                let _ = v.drain(0..d).count();
            }
            if !v.is_empty() {
                let sw = v.swap_remove(0);
                h = mix(h, sw as u32 as u64);
            }
            v.truncate(1);
            v.push(cur.wrapping_add(km as i32));
            v.push((km >> 24) as i32);
            step += 1;
        }
        let len2 = v.len() as u32;
        let first2 = v[0];
        let last2 = v[v.len() - 1];
        let sum2 = v.iter().copied().fold(0_i32, i32::wrapping_add);
        h = mix(h, (len2 as u64) ^ ((first2 as u32 as u64) << 16) ^ ((last2 as u32 as u64) << 32));
        mix(h, sum2 as u32 as u64)
    }

    pub fn run(a: i32, b: u32, flag: bool) -> u64 {
        let cp = CellPair {
            x: Cell::new(black_box(a)),
            y: Cell::new(black_box(b)),
            flag: Cell::new(black_box(flag)),
        };
        let r_cell = cell_alias_between_reads(black_box(&cp), black_box(&cp), ${k1});

        let rh = RefCell::new(RefHolder {
            items: vec![${vecElems}],
            sum: a,
            state: HolderState::Single(a),
        });
        let r_refcell = refcell_between_reads(black_box(&rh), black_box(&rh), a ^ ${k2});
        let r_closure = closure_between_reads(a, b);
        let r_swap = swap_replace_between_reads(a, b);
        let r_raw = raw_ptr_between_reads(a, b);
        let r_vec = vec_guard_loop_between_reads(a, b);

        let mut h = mix(r_cell, r_refcell);
        h = mix(h, r_closure);
        h = mix(h, r_swap);
        h = mix(h, r_raw);
        mix(h, r_vec)
    }
}`;

  return {
    code,
    features: [`aliasing=cell+refcell+closure+swap+raw+vec(trips=${loopTrips})`],
  };
}

/**
 * Family 3 (`unsize`): zero-length & ZST array unsizing (`[u32; 0]`, `[u32; N]`, `[(); Z]`)
 * across `&`, `&mut`, `Box`, `Rc`, `Arc`, custom DST structs, `ptr::addr_eq`, `split_at_mut`,
 * and `Vec` shrink + regrow.
 */
function buildUnsizeFamily(rng) {
  const arrN = rng.int(2, 6);
  const zstZ = rng.int(2, 6);
  const midN = rng.int(0, arrN);
  const midZ = rng.int(0, zstZ);
  const useZstDrop = rng.bool(2, 3);
  const k1 = rng.int(3, 83);
  const k2 = rng.int(7, 199);

  const mkArrExpr = (base) =>
    `[${Array.from({ length: arrN }, (_, i) => `${base}.wrapping_add(${(i + 1) * k1}_u32) ^ ${i * k2}_u32`).join(', ')}]`;

  const zstDropDefs = useZstDrop
    ? `
    thread_local! {
        static ZST_DROPS: Cell<u32> = const { Cell::new(0) };
    }

    struct ZstDrop;
    impl Drop for ZstDrop {
        fn drop(&mut self) {
            ZST_DROPS.with(|c| c.set(c.get().wrapping_add(1)));
        }
    }`
    : '';

  const zstDropBody = useZstDrop
    ? `
        ZST_DROPS.with(|c| c.set(0));
        let bzd: Box<[ZstDrop; ${zstZ}]> = black_box(Box::new([${Array.from({ length: zstZ }, () => 'ZstDrop').join(', ')}]));
        let pbzd = Box::as_ptr(&bzd);
        let sbzd: Box<[ZstDrop]> = bzd;
        let bzd_ok = ptr::addr_eq(pbzd, Box::as_ptr(&sbzd)) && sbzd.len() == ${zstZ};
        drop(sbzd);

        let rzd: Rc<[ZstDrop; ${zstZ}]> = black_box(Rc::new([${Array.from({ length: zstZ }, () => 'ZstDrop').join(', ')}]));
        let przd = Rc::as_ptr(&rzd);
        let srzd: Rc<[ZstDrop]> = rzd;
        let rzd_ok = ptr::addr_eq(przd, Rc::as_ptr(&srzd)) && srzd.len() == ${zstZ};
        drop(srzd);
        let zst_drops = ZST_DROPS.with(Cell::get);
        h = mix(h, (u64::from(bzd_ok) << 1) | u64::from(rzd_ok) | ((zst_drops as u64) << 8));`
    : '';

  const code = `mod fam_unsize {
    ${useZstDrop ? 'use std::cell::Cell;\n    ' : ''}use std::hint::black_box;
    use std::ptr;
    use std::rc::Rc;
    use std::sync::Arc;

    #[inline(always)]
    fn mix(h: u64, v: u64) -> u64 {
        h.wrapping_mul(0x100000001b3_u64) ^ v
    }
${zstDropDefs}

    #[repr(C)]
    struct WithZst {
        head: u32,
        empty: [u32; 0],
        units: [(); ${zstZ}],
    }

    #[repr(C)]
    struct TailWrap<T: ?Sized> {
        head: u32,
        tail: T,
    }

    #[inline(never)]
    fn split_u32_mut(s: &mut [u32], mid: usize) -> (&mut [u32], &mut [u32]) {
        s.split_at_mut(mid)
    }

    #[inline(never)]
    fn split_unit_mut(s: &mut [()], mid: usize) -> (&mut [()], &mut [()]) {
        s.split_at_mut(mid)
    }

    #[inline(never)]
    fn roundtrip_u32(s: &[u32]) -> (*const u32, usize, u64) {
        let mut sum: u64 = 0x1337_u64;
        for &v in s {
            sum = mix(sum, v as u64);
        }
        (s.as_ptr(), s.len(), sum)
    }

    #[inline(never)]
    fn tail_units(s: &[()]) -> &[()] {
        if let [_, rest @ ..] = s {
            rest
        } else {
            s
        }
    }

    pub fn run(a: i32, b: u32, flag: bool) -> u64 {
        let mut h: u64 = 0x6a09e667f3bcc908_u64;

        // 1. Stack [u32; 0] -> &[u32] / *const [u32] / &mut [u32] + split_at_mut(0).
        let mut a0 = black_box([0_u32; 0]);
        let p0 = ptr::from_ref(&a0);
        let q0: *const [u32] = p0;
        let r0: &[u32] = &a0;
        let (rt0_ptr, rt0_len, rt0_sum) = roundtrip_u32(r0);
        let mut ok0: u64 = 0;
        ok0 |= u64::from(ptr::addr_eq(p0, q0));
        ok0 |= u64::from(ptr::addr_eq(p0, p0 as *const u32)) << 1;
        ok0 |= u64::from(ptr::addr_eq(&a0, r0)) << 2;
        ok0 |= u64::from(ptr::addr_eq(&a0, rt0_ptr)) << 3;
        ok0 |= u64::from(q0.len() == 0 && rt0_len == 0) << 4;
        {
            let m0: &mut [u32] = &mut a0;
            let base0 = m0.as_ptr();
            let (l0, r0m) = split_u32_mut(m0, 0);
            ok0 |= u64::from(ptr::addr_eq(base0, l0.as_ptr()) && ptr::addr_eq(base0, r0m.as_ptr())) << 5;
            ok0 |= u64::from(l0.is_empty() && r0m.is_empty()) << 6;
        }
        h = mix(h, ok0 ^ rt0_sum);

        // 2. Stack [u32; N] -> &mut [u32] + split_at_mut(mid) + custom-MIR mutation.
        let mut an = black_box(${mkArrExpr('b')});
        let base_an = an.as_ptr();
        let (ln, rn) = split_u32_mut(&mut an, ${midN});
        let split_n_ok = ptr::addr_eq(base_an, ln.as_ptr())
            && ptr::addr_eq(base_an.wrapping_add(${midN}), rn.as_ptr())
            && ln.len() == ${midN}
            && rn.len() == ${arrN - midN};
        let km = super::mir_kernel_primary(a, b, flag);
        for elem in ln.iter_mut() {
            *elem = elem.wrapping_add(km as u32);
        }
        for elem in rn.iter_mut() {
            *elem ^= (km >> 32) as u32;
        }
        let (_, an_len, an_sum) = roundtrip_u32(&an);
        h = mix(h, an_sum ^ (an_len as u64) ^ (u64::from(split_n_ok) << 12));

        // 3. Stack [(); 0] and [(); Z] -> [()] + split_at_mut + tail subslice.
        let z0 = black_box([(); 0]);
        let rz0: &[()] = &z0;
        let mut zu = black_box([(); ${zstZ}]);
        let rzu: &[()] = &zu;
        let rest_u = tail_units(rzu);
        let z_ok1 = ptr::addr_eq(&z0, rz0)
            && rz0.is_empty()
            && ptr::addr_eq(&zu, rzu)
            && ptr::addr_eq(&zu, &rzu[0])
            && ptr::addr_eq(rzu.as_ptr(), rest_u.as_ptr())
            && rzu.len() == ${zstZ}
            && rest_u.len() == ${zstZ - 1};
        let (zl, zr) = split_unit_mut(&mut zu, ${midZ});
        let z_ok2 = ptr::addr_eq(zl.as_ptr(), zr.as_ptr())
            && zl.len() == ${midZ}
            && zr.len() == ${zstZ - midZ};
        h = mix(h, (u64::from(z_ok1) << 1) | u64::from(z_ok2));

        // 4. #[repr(C)] struct with non-zero-offset [u32; 0] and [(); Z] fields.
        let mut wz = black_box(WithZst {
            head: b.wrapping_add(${k1}_u32),
            empty: [],
            units: [(); ${zstZ}],
        });
        let p_head = ptr::from_ref(&wz.head);
        let p_empty = ptr::from_ref(&wz.empty);
        let p_units = ptr::from_ref(&wz.units);
        let (fe_l, fe_r) = split_u32_mut(&mut wz.empty, 0);
        let fe_ok = ptr::addr_eq(p_empty, fe_l.as_ptr())
            && ptr::addr_eq(p_empty, fe_r.as_ptr())
            && !ptr::addr_eq(p_head, fe_l.as_ptr())
            && fe_l.is_empty();
        let (fu_l, fu_r) = split_unit_mut(&mut wz.units, ${midZ});
        let fu_ok = ptr::addr_eq(p_units, fu_l.as_ptr())
            && ptr::addr_eq(p_units, fu_r.as_ptr())
            && !ptr::addr_eq(p_head, fu_l.as_ptr())
            && fu_l.len() == ${midZ}
            && fu_r.len() == ${zstZ - midZ};
        h = mix(h, (wz.head as u64) ^ (u64::from(fe_ok) << 4) ^ (u64::from(fu_ok) << 5));

        // 5. Custom #[repr(C)] DST TailWrap<[u32; 0]>, TailWrap<[u32; N]>, TailWrap<[(); Z]>.
        let tw0 = black_box(TailWrap { head: 11_u32, tail: [0_u32; 0] });
        let tw0_u: &TailWrap<[u32]> = &tw0;
        let twn = black_box(TailWrap { head: 22_u32, tail: ${mkArrExpr('b.wrapping_add(3_u32)')} });
        let twn_u: &TailWrap<[u32]> = &twn;
        let twz = black_box(TailWrap { head: 33_u32, tail: [(); ${zstZ}] });
        let twz_u: &TailWrap<[()]> = &twz;
        let dst_ok = ptr::addr_eq(&tw0.tail, tw0_u.tail.as_ptr())
            && !ptr::addr_eq(&tw0_u.head, tw0_u.tail.as_ptr())
            && tw0_u.tail.is_empty()
            && ptr::addr_eq(&twn.tail, twn_u.tail.as_ptr())
            && !ptr::addr_eq(&twn_u.head, twn_u.tail.as_ptr())
            && twn_u.tail.len() == ${arrN}
            && ptr::addr_eq(&twz.tail, twz_u.tail.as_ptr())
            && !ptr::addr_eq(&twz_u.head, twz_u.tail.as_ptr())
            && twz_u.tail.len() == ${zstZ};
        h = mix(h, u64::from(dst_ok) ^ roundtrip_u32(&twn_u.tail).2);

        // 6. Smart-pointer unsizing: Rc, Arc, Box for [u32; 0], [u32; N], [(); Z].
        let rc0: Rc<[u32; 0]> = black_box(Rc::new([]));
        let prc0 = Rc::as_ptr(&rc0);
        let src0: Rc<[u32]> = rc0;
        let rc0_ok = ptr::addr_eq(prc0, Rc::as_ptr(&src0)) && src0.is_empty();

        let rcc: Rc<[u32; 0]> = black_box(Rc::new_cyclic(|_| []));
        let prcc = Rc::as_ptr(&rcc);
        let srcc: Rc<[u32]> = rcc;
        let rcc_ok = ptr::addr_eq(prcc, Rc::as_ptr(&srcc)) && srcc.is_empty();

        let rcn: Rc<[u32; ${arrN}]> = black_box(Rc::new(${mkArrExpr('b')}));
        let prcn = Rc::as_ptr(&rcn);
        let srcn: Rc<[u32]> = rcn;
        let rcn_ok = ptr::addr_eq(prcn, Rc::as_ptr(&srcn)) && srcn.len() == ${arrN};

        let rcz: Rc<[(); ${zstZ}]> = black_box(Rc::new([(); ${zstZ}]));
        let prcz = Rc::as_ptr(&rcz);
        let srcz: Rc<[()]> = rcz;
        let rcz_ok = ptr::addr_eq(prcz, Rc::as_ptr(&srcz)) && srcz.len() == ${zstZ};

        let arc0: Arc<[u32; 0]> = black_box(Arc::new([]));
        let parc0 = Arc::as_ptr(&arc0);
        let sarc0: Arc<[u32]> = arc0;
        let arc0_ok = ptr::addr_eq(parc0, Arc::as_ptr(&sarc0)) && sarc0.is_empty();

        let arcn: Arc<[u32; ${arrN}]> = black_box(Arc::new(${mkArrExpr('b.wrapping_add(19_u32)')}));
        let parcn = Arc::as_ptr(&arcn);
        let sarcn: Arc<[u32]> = arcn;
        let arcn_ok = ptr::addr_eq(parcn, Arc::as_ptr(&sarcn)) && sarcn.len() == ${arrN};

        let arcz: Arc<[(); ${zstZ}]> = black_box(Arc::new([(); ${zstZ}]));
        let parcz = Arc::as_ptr(&arcz);
        let sarcz: Arc<[()]> = arcz;
        let arcz_ok = ptr::addr_eq(parcz, Arc::as_ptr(&sarcz)) && sarcz.len() == ${zstZ};

        let box0: Box<[u32; 0]> = black_box(Box::new([]));
        let pbox0 = Box::as_ptr(&box0);
        let sbox0: Box<[u32]> = box0;
        let box0_ok = ptr::addr_eq(pbox0, Box::as_ptr(&sbox0)) && sbox0.is_empty();

        let boxn: Box<[u32; ${arrN}]> = black_box(Box::new(${mkArrExpr('b ^ 0xaa_u32')}));
        let pboxn = Box::as_ptr(&boxn);
        let mut sboxn: Box<[u32]> = boxn;
        let boxn_ok = ptr::addr_eq(pboxn, Box::as_ptr(&sboxn)) && sboxn.len() == ${arrN};
        {
            let (bl, br) = split_u32_mut(&mut sboxn, ${midN});
            if let Some(first) = bl.first_mut() {
                *first = first.wrapping_add(${k2}_u32);
            }
            if let Some(last) = br.last_mut() {
                *last ^= ${k1}_u32;
            }
        }

        let boxz: Box<[(); ${zstZ}]> = black_box(Box::new([(); ${zstZ}]));
        let pboxz = Box::as_ptr(&boxz);
        let sboxz: Box<[()]> = boxz;
        let boxz_ok = ptr::addr_eq(pboxz, Box::as_ptr(&sboxz)) && sboxz.len() == ${zstZ};

        let mut sp_bits: u64 = 0;
        sp_bits |= u64::from(rc0_ok);
        sp_bits |= u64::from(rcc_ok) << 1;
        sp_bits |= u64::from(rcn_ok) << 2;
        sp_bits |= u64::from(rcz_ok) << 3;
        sp_bits |= u64::from(arc0_ok) << 4;
        sp_bits |= u64::from(arcn_ok) << 5;
        sp_bits |= u64::from(arcz_ok) << 6;
        sp_bits |= u64::from(box0_ok) << 7;
        sp_bits |= u64::from(boxn_ok) << 8;
        sp_bits |= u64::from(boxz_ok) << 9;
        h = mix(h, sp_bits ^ roundtrip_u32(&srcn).2 ^ roundtrip_u32(&sarcn).2 ^ roundtrip_u32(&sboxn).2);
${zstDropBody}

        // 7. Vec shrink + regrow + empty-slice split_at_mut (never observes capacity).
        let mut v: Vec<u32> = vec![${Array.from({ length: arrN + 2 }, (_, i) => `b.wrapping_add(${(i + 1) * 13}_u32)`).join(', ')}];
        {
            let (vl, vr) = split_u32_mut(&mut v, ${midN});
            for x in vl.iter_mut() {
                *x = x.wrapping_add(5_u32);
            }
            for x in vr.iter_mut() {
                *x ^= 0x1f_u32;
            }
        }
        v.truncate(1);
        v.shrink_to_fit();
        h = mix(h, (v.len() as u64) ^ (v[0] as u64));
        let mut k: u32 = 0;
        while k < ${arrN + 1}_u32 {
            let m = super::mir_helper_checked(a, (v[0] as i32).wrapping_add(k as i32), b.wrapping_add(k));
            v.push(m as u32);
            k += 1;
        }
        let (_, v_len, v_sum) = roundtrip_u32(&v);
        h = mix(h, v_sum ^ (v_len as u64));

        // Shrink all the way to empty, split_at_mut(0), then regrow.
        let mut v0: Vec<u32> = vec![b, b.wrapping_add(1), b.wrapping_add(2)];
        v0.clear();
        v0.shrink_to_fit();
        {
            let (el, er) = split_u32_mut(&mut v0, 0);
            h = mix(h, u64::from(el.is_empty() && er.is_empty() && ptr::addr_eq(el.as_ptr(), er.as_ptr())));
        }
        v0.push(b ^ ${k1}_u32);
        v0.push(b.wrapping_add(${k2}_u32));
        h = mix(h, roundtrip_u32(&v0).2 ^ (v0.len() as u64));

        // ZST Vec<()> shrink + regrow.
        let mut vz: Vec<()> = vec![(); ${zstZ}];
        vz.truncate(1);
        vz.shrink_to_fit();
        vz.push(());
        vz.push(());
        let (vzl, vzr) = split_unit_mut(&mut vz, 1);
        mix(h, ((vzl.len() as u64) << 4) ^ (vzr.len() as u64))
    }
}`;

  return {
    code,
    features: [`unsize=n${arrN},z${zstZ},mid${midN}/${midZ},zdrop=${useZstDrop}`],
  };
}

/**
 * Family 4 (`traits`): multi-instantiation generic traits (`Tag<u8>` + `Tag<u16>` [+ `Tag<u32>`]),
 * `self: Box<Self>` / `self: Rc<Self>` / `self: Arc<Self>` (and optional `Pin`) `dyn` receivers,
 * `&dyn AsRef<str>` / `&dyn AsRef<[u8]>` on `String`/`Box<str>`/`&str`, and indirect `fn` pointers.
 */
function buildTraitsFamily(rng) {
  const k1 = rng.int(3, 79);
  const k2 = rng.int(11, 193);
  const k3 = rng.int(5, 47);
  const usePin = rng.bool(2, 3);
  const useTag32 = rng.bool(1, 2);
  const words = ['alpha', 'beta-42', 'mires_dyn', 'rust-mir', 'tag_vtable', 'str_ref'];
  const word1 = rng.pick(words);
  const word2 = rng.pick(words);

  const pinMethods = usePin
    ? `
        fn via_pin_rc(self: Pin<Rc<Self>>, k: u32) -> u64;
        fn via_pin_arc(self: Pin<Arc<Self>>, k: u32) -> u64;`
    : '';
  const pinStatefulImpl = usePin
    ? `
        fn via_pin_rc(self: Pin<Rc<Self>>, k: u32) -> u64 {
            let m = super::mir_kernel_primary(self.a, self.b.wrapping_add(k), false);
            mix(m, (self.text.len() as u64) ^ 0x3300_u64)
        }
        fn via_pin_arc(self: Pin<Arc<Self>>, k: u32) -> u64 {
            let m = super::mir_helper_checked(self.a, k as i32, self.b);
            mix(m, (self.text.len() as u64) ^ 0x4400_u64)
        }`
    : '';
  const pinUnitImpl = usePin
    ? `
        fn via_pin_rc(self: Pin<Rc<Self>>, k: u32) -> u64 {
            (k as u64).wrapping_mul(17_u64).wrapping_add(303_u64)
        }
        fn via_pin_arc(self: Pin<Arc<Self>>, k: u32) -> u64 {
            (k as u64).wrapping_mul(19_u64).wrapping_add(404_u64)
        }`
    : '';
  const pinDispatchFns = usePin
    ? `
    #[inline(never)]
    fn dispatch_pin_rc(x: Pin<Rc<dyn RecvOp>>, k: u32) -> u64 {
        x.via_pin_rc(k)
    }

    #[inline(never)]
    fn dispatch_pin_arc(x: Pin<Arc<dyn RecvOp>>, k: u32) -> u64 {
        x.via_pin_arc(k)
    }`
    : '';
  const pinCalls = usePin
    ? `
        let pr1 = dispatch_pin_rc(black_box(Rc::pin(mk_state(4)) as Pin<Rc<dyn RecvOp>>), b.wrapping_add(4));
        let pa1 = dispatch_pin_arc(black_box(Arc::pin(mk_state(5)) as Pin<Arc<dyn RecvOp>>), b.wrapping_add(5));
        let upr = dispatch_pin_rc(black_box(Rc::pin(DynUnit) as Pin<Rc<dyn RecvOp>>), 14);
        let upa = dispatch_pin_arc(black_box(Arc::pin(DynUnit) as Pin<Arc<dyn RecvOp>>), 15);
        h = mix(h, mix(pr1, pa1) ^ mix(upr, upa));`
    : '';

  const tag32Defs = useTag32
    ? `
    impl Tag<u32> for Multi {
        fn tag(&self, extra: u32) -> u32 {
            self.base.wrapping_mul(3_u32).wrapping_add(extra).wrapping_add(32_u32)
        }
        fn mix_val(&self, x: i32) -> u64 {
            super::mir_kernel_primary(self.bias ^ x, self.base.wrapping_add(32_u32), true)
        }
    }

    impl Tag<u32> for AltMulti {
        fn tag(&self, extra: u32) -> u32 {
            self.0.wrapping_add(extra).wrapping_add(320_u32)
        }
        fn mix_val(&self, x: i32) -> u64 {
            super::mir_helper_checked(x, self.0 as i32, 32_u32)
        }
    }

    #[inline(never)]
    fn call_tag_u32(x: &dyn Tag<u32>, k: u32, salt: i32) -> u64 {
        mix(x.mix_val(salt), x.tag(k) as u64)
    }`
    : '';

  const tag32Calls = useTag32
    ? `
        let t32_m = call_tag_u32(black_box(&m as &dyn Tag<u32>), b.wrapping_add(7), a);
        let t32_a = call_tag_u32(black_box(&alt as &dyn Tag<u32>), b.wrapping_add(9), a ^ ${k1});
        h = mix(h, t32_m ^ t32_a.rotate_left(9));`
    : '';

  const code = `mod fam_traits {
    use std::hint::black_box;
    ${usePin ? 'use std::pin::Pin;\n    ' : ''}use std::rc::Rc;
    use std::sync::Arc;

    #[inline(always)]
    fn mix(h: u64, v: u64) -> u64 {
        h.wrapping_mul(0x100000001b3_u64) ^ v
    }

    trait Tag<T> {
        fn tag(&self, extra: T) -> u32;
        fn mix_val(&self, x: i32) -> u64;
    }

    struct Multi {
        base: u32,
        bias: i32,
    }

    struct AltMulti(u32);

    impl Tag<u8> for Multi {
        fn tag(&self, extra: u8) -> u32 {
            self.base.wrapping_add(extra as u32).wrapping_add(8_u32)
        }
        fn mix_val(&self, x: i32) -> u64 {
            super::mir_kernel_primary(self.bias.wrapping_add(x), self.base, false)
        }
    }

    impl Tag<u16> for Multi {
        fn tag(&self, extra: u16) -> u32 {
            self.base.wrapping_mul(2_u32).wrapping_add(extra as u32).wrapping_add(16_u32)
        }
        fn mix_val(&self, x: i32) -> u64 {
            super::mir_helper_checked(self.bias, x, self.base.wrapping_add(16_u32))
        }
    }

    impl Tag<u8> for AltMulti {
        fn tag(&self, extra: u8) -> u32 {
            (self.0 ^ (extra as u32)).wrapping_add(80_u32)
        }
        fn mix_val(&self, x: i32) -> u64 {
            super::mir_kernel_primary(x, self.0 ^ 8_u32, true)
        }
    }

    impl Tag<u16> for AltMulti {
        fn tag(&self, extra: u16) -> u32 {
            (self.0 ^ ((extra as u32) << 1)).wrapping_add(160_u32)
        }
        fn mix_val(&self, x: i32) -> u64 {
            super::mir_helper_checked(x, (self.0 as i32) ^ ${k2}, self.0)
        }
    }
${tag32Defs}

    #[inline(never)]
    fn call_tag_u8(x: &dyn Tag<u8>, k: u8, salt: i32) -> u64 {
        mix(x.mix_val(salt), x.tag(k) as u64)
    }

    #[inline(never)]
    fn call_tag_u8_alt(x: &dyn Tag<u8>, k: u8, salt: i32) -> u64 {
        mix(x.tag(k.wrapping_add(3)) as u64, x.mix_val(salt ^ ${k1}))
    }

    #[inline(never)]
    fn call_tag_u16(x: &dyn Tag<u16>, k: u16, salt: i32) -> u64 {
        mix(x.mix_val(salt), x.tag(k) as u64)
    }

    trait RecvOp {
        fn via_box(self: Box<Self>, k: u32) -> u64;
        fn via_rc(self: Rc<Self>, k: u32) -> u64;
        fn via_arc(self: Arc<Self>, k: u32) -> u64;${pinMethods}
    }

    struct DynState {
        a: i32,
        b: u32,
        text: String,
    }

    struct DynUnit;

    impl RecvOp for DynState {
        fn via_box(self: Box<Self>, k: u32) -> u64 {
            let m = super::mir_kernel_primary(self.a, self.b ^ k, true);
            mix(m, (self.text.len() as u64) ^ 0x1100_u64)
        }
        fn via_rc(self: Rc<Self>, k: u32) -> u64 {
            let m = super::mir_helper_checked(self.a, k as i32, self.b);
            let b0 = self.text.as_bytes().first().copied().unwrap_or(0) as u64;
            mix(m, (self.text.len() as u64) ^ (b0 << 8) ^ 0x2200_u64)
        }
        fn via_arc(self: Arc<Self>, k: u32) -> u64 {
            let m = super::mir_kernel_primary(self.a.wrapping_add(k as i32), self.b, false);
            let bn = self.text.as_bytes().last().copied().unwrap_or(0) as u64;
            mix(m, (self.text.len() as u64) ^ (bn << 8) ^ 0x5500_u64)
        }${pinStatefulImpl}
    }

    impl RecvOp for DynUnit {
        fn via_box(self: Box<Self>, k: u32) -> u64 {
            (k as u64).wrapping_mul(11_u64).wrapping_add(101_u64)
        }
        fn via_rc(self: Rc<Self>, k: u32) -> u64 {
            (k as u64).wrapping_mul(13_u64).wrapping_add(202_u64)
        }
        fn via_arc(self: Arc<Self>, k: u32) -> u64 {
            (k as u64).wrapping_mul(23_u64).wrapping_add(505_u64)
        }${pinUnitImpl}
    }

    #[inline(never)]
    fn dispatch_box(x: Box<dyn RecvOp>, k: u32) -> u64 {
        x.via_box(k)
    }

    #[inline(never)]
    fn dispatch_rc(x: Rc<dyn RecvOp>, k: u32) -> u64 {
        x.via_rc(k)
    }

    #[inline(never)]
    fn dispatch_arc(x: Arc<dyn RecvOp>, k: u32) -> u64 {
        x.via_arc(k)
    }
${pinDispatchFns}

    #[inline(never)]
    fn hash_as_str(s: &dyn AsRef<str>) -> u64 {
        let r = s.as_ref();
        let mut h: u64 = 0xcbf29ce484222325_u64 ^ (r.len() as u64);
        for &byte in r.as_bytes() {
            h = mix(h, byte as u64);
        }
        h
    }

    #[inline(never)]
    fn hash_as_bytes(s: &dyn AsRef<[u8]>) -> u64 {
        let bytes = s.as_ref();
        let mut h: u64 = 0x84222325cbf29ce4_u64 ^ (bytes.len() as u64);
        for &byte in bytes {
            h = mix(h, byte as u64);
        }
        h
    }

    #[inline(never)]
    fn fn_mix_1(a: i32, b: u32, flag: bool) -> u64 {
        let v = super::mir_helper_checked(a, ${k2}, b);
        if flag { v.rotate_left(7) } else { v ^ 0x5a5a_u64 }
    }

    #[inline(never)]
    fn fn_mix_2(a: i32, b: u32, flag: bool) -> u64 {
        let x = (a as u32 as u64).wrapping_mul(257_u64) ^ (b as u64);
        if flag { x ^ ${k3}_u64 } else { x.wrapping_add(${k1}_u64) }
    }

    #[inline(never)]
    fn apply_fn(f: fn(i32, u32, bool) -> u64, a: i32, b: u32, flag: bool) -> u64 {
        f(a, b, flag)
    }

    #[inline(never)]
    fn apply_tag_fn(f: fn(&dyn Tag<u8>, u8, i32) -> u64, x: &dyn Tag<u8>, k: u8, salt: i32) -> u64 {
        f(x, k, salt)
    }

    pub fn run(a: i32, b: u32, flag: bool) -> u64 {
        let mut h: u64 = 0x766a0abb3c77b2a8_u64;

        // 1. Multi-instantiation generic trait Tag<u8> + Tag<u16> on the same concrete types.
        let m = black_box(Multi { base: b & 0xffff_u32, bias: a });
        let alt = black_box(AltMulti((b >> 4) ^ ${k1}_u32));
        let u8_objs: [&dyn Tag<u8>; 2] = [&m, &alt];
        let u16_objs: [&dyn Tag<u16>; 2] = [&m, &alt];
        for (i, obj) in u8_objs.iter().enumerate() {
            h = mix(h, call_tag_u8(black_box(*obj), (b as u8).wrapping_add(i as u8), a));
        }
        for (i, obj) in u16_objs.iter().enumerate() {
            h = mix(h, call_tag_u16(black_box(*obj), (b as u16).wrapping_add(i as u16), a));
        }
        let b8: Box<dyn Tag<u8>> = black_box(Box::new(Multi { base: (b & 0xfff_u32).wrapping_add(1), bias: a ^ ${k3} }));
        let b16: Box<dyn Tag<u16>> = black_box(Box::new(Multi { base: (b & 0xfff_u32).wrapping_add(2), bias: a.wrapping_add(${k1}) }));
        h = mix(h, (b8.tag(5_u8) as u64) ^ ((b16.tag(9_u16) as u64) << 16));
        h = mix(h, b8.mix_val(a) ^ b16.mix_val(a ^ 1));
${tag32Calls}

        // 2. dyn receivers: self: Box<Self>, self: Rc<Self>, self: Arc<Self> (plus ZST DynUnit).
        let mk_state = |salt: u32| -> DynState {
            let mut text = String::from(${JSON.stringify(word1)});
            text.push('_');
            text.push_str(${JSON.stringify(word2)});
            if (salt & 1) != 0 {
                text.push('!');
            }
            DynState {
                a: black_box(a.wrapping_add(salt as i32)),
                b: black_box(b.wrapping_add(salt)),
                text,
            }
        };
        let rc_dyn: Rc<dyn RecvOp> = Rc::new(mk_state(1));
        let rc_dyn_clone = Rc::clone(&rc_dyn);
        let rc_cnt = Rc::strong_count(&rc_dyn) as u64;
        let r_rc1 = dispatch_rc(black_box(rc_dyn), b.wrapping_add(1));
        let r_rc2 = dispatch_rc(black_box(rc_dyn_clone), b.wrapping_add(2));

        let arc_dyn: Arc<dyn RecvOp> = Arc::new(mk_state(2));
        let arc_dyn_clone = Arc::clone(&arc_dyn);
        let arc_cnt = Arc::strong_count(&arc_dyn) as u64;
        let r_arc1 = dispatch_arc(black_box(arc_dyn), b.wrapping_add(3));
        let r_arc2 = dispatch_arc(black_box(arc_dyn_clone), b.wrapping_add(4));

        let r_box = dispatch_box(black_box(Box::new(mk_state(3)) as Box<dyn RecvOp>), b.wrapping_add(5));
        let u_box = dispatch_box(black_box(Box::new(DynUnit) as Box<dyn RecvOp>), 11);
        let u_rc = dispatch_rc(black_box(Rc::new(DynUnit) as Rc<dyn RecvOp>), 12);
        let u_arc = dispatch_arc(black_box(Arc::new(DynUnit) as Arc<dyn RecvOp>), 13);
        h = mix(h, rc_cnt ^ (arc_cnt << 4) ^ r_rc1 ^ r_rc2.rotate_left(5));
        h = mix(h, r_arc1 ^ r_arc2.rotate_left(7) ^ r_box);
        h = mix(h, u_box ^ u_rc.rotate_left(3) ^ u_arc.rotate_left(11));
${pinCalls}

        // 3. &dyn AsRef<str> and &dyn AsRef<[u8]> on String, Box<str>, and &str.
        let mut owned = String::from(${JSON.stringify(word1)});
        owned.push(':');
        owned.push_str(${JSON.stringify(word2)});
        let boxed_s: Box<str> = owned.clone().into_boxed_str();
        let lit: &str = ${JSON.stringify(word2)};
        let as_str_list: [&dyn AsRef<str>; 3] = [&owned, &boxed_s, &lit];
        for s_ref in as_str_list {
            h = mix(h, hash_as_str(black_box(s_ref)));
        }
        h = mix(h, hash_as_bytes(black_box(&owned as &dyn AsRef<[u8]>)));
        h = mix(h, hash_as_bytes(black_box(&lit as &dyn AsRef<[u8]>)));

        // 4. Indirect fn pointers (including custom-MIR kernel fn pointer & dyn-accepting fn pointer).
        let fn_table: [fn(i32, u32, bool) -> u64; 3] = [
            super::mir_kernel_primary,
            fn_mix_1,
            fn_mix_2,
        ];
        let mut step: usize = 0;
        while step < 3 {
            let idx = (black_box(step).wrapping_add((b & 3) as usize)) % fn_table.len();
            let f = fn_table[idx];
            h = mix(h, apply_fn(f, a.wrapping_add(step as i32), b ^ (step as u32), flag ^ ((step & 1) != 0)));
            step += 1;
        }
        let tag_fn: fn(&dyn Tag<u8>, u8, i32) -> u64 = if black_box(flag) {
            call_tag_u8
        } else {
            call_tag_u8_alt
        };
        mix(h, apply_tag_fn(tag_fn, black_box(&m as &dyn Tag<u8>), (b & 0xff) as u8, a))
    }
}`;

  return {
    code,
    features: [`traits=tag${useTag32 ? '8/16/32' : '8/16'}+recv${usePin ? '+pin' : ''}+asref+fnptr`],
  };
}

export function generateCustomMirProgram(seed, dialect = 'mixed', family = 'all') {
  if (!VALID_DIALECTS.includes(dialect)) {
    throw new Error(`invalid --dialect '${dialect}'; expected ${VALID_DIALECTS.join('|')}`);
  }
  if (!VALID_FAMILIES.includes(family)) {
    throw new Error(`invalid --family '${family}'; expected ${VALID_FAMILIES.join('|')}`);
  }
  const rng = new SplitMix64(seed);
  const primaryAttr =
    dialect === 'built'
      ? '#[custom_mir(dialect = "built")]'
      : '#[custom_mir(dialect = "runtime", phase = "optimized")]';
  const secondaryAttr =
    dialect === 'runtime'
      ? '#[custom_mir(dialect = "runtime", phase = "optimized")]'
      : '#[custom_mir(dialect = "built")]';

  const primary = buildPrimaryMirFn(rng, primaryAttr, 'mir_kernel_primary', dialect === 'built');
  const secondary = buildSecondaryBuiltHelper(rng, secondaryAttr, 'mir_helper_checked');

  const cases = [
    { a: 0, b: 0, flag: false },
    { a: -1, b: 0xffffffff, flag: true },
    { a: 2147483647, b: 1, flag: true },
    { a: -2147483648, b: 2, flag: false },
    {
      a: rng.int(-100000, 100000),
      b: rng.int(0, 0x7fffffff),
      flag: rng.bool(),
    },
    {
      a: rng.int(-1000000, 1000000),
      b: rng.int(0, 0x7fffffff),
      flag: rng.bool(),
    },
  ];

  const { active, rcModeHint } = resolveActiveFamilies(seed, family);
  const familyModules = [];
  const familyCalls = [];
  const features = [...primary.features, ...secondary.features];

  const famSeedA = cases[4].a;
  const famSeedB = cases[4].b;
  const famFlag = cases[4].flag;

  for (const fam of active) {
    let built;
    if (fam === 'rc') {
      built = buildRcFamily(familyRng(seed, 0x1111), rcModeHint);
      familyCalls.push(`    let r_rc = fam_rc::run(${famSeedA}_i32, ${famSeedB}_u32, ${famFlag});
    checksum = checksum.wrapping_mul(0x100000001b3_u64) ^ r_rc;
    println!("fam=rc out={:016x}", r_rc);`);
    } else if (fam === 'aliasing') {
      built = buildAliasingFamily(familyRng(seed, 0x2222));
      familyCalls.push(`    let r_aliasing = fam_aliasing::run(${famSeedA}_i32, ${famSeedB}_u32, ${famFlag});
    checksum = checksum.wrapping_mul(0x100000001b3_u64) ^ r_aliasing;
    println!("fam=aliasing out={:016x}", r_aliasing);`);
    } else if (fam === 'unsize') {
      built = buildUnsizeFamily(familyRng(seed, 0x3333));
      familyCalls.push(`    let r_unsize = fam_unsize::run(${famSeedA}_i32, ${famSeedB}_u32, ${famFlag});
    checksum = checksum.wrapping_mul(0x100000001b3_u64) ^ r_unsize;
    println!("fam=unsize out={:016x}", r_unsize);`);
    } else if (fam === 'traits') {
      built = buildTraitsFamily(familyRng(seed, 0x4444));
      familyCalls.push(`    let r_traits = fam_traits::run(${famSeedA}_i32, ${famSeedB}_u32, ${famFlag});
    checksum = checksum.wrapping_mul(0x100000001b3_u64) ^ r_traits;
    println!("fam=traits out={:016x}", r_traits);`);
    }
    familyModules.push(built.code);
    features.push(...built.features);
  }

  const activeLabel = active.length === 0 ? 'core' : `core+${active.join('+')}`;
  const caseLines = cases.map((c) => `        (${c.a}_i32, ${c.b}_u32, ${c.flag}),`);
  const familyModSection = familyModules.length > 0 ? `\n${familyModules.join('\n\n')}\n` : '';
  const familyCallSection = familyCalls.length > 0 ? `\n${familyCalls.join('\n')}` : '';

  return `// Custom-MIR differential fuzz case: seed=${seed} dialect=${dialect} family=${family} active=${activeLabel}
// Axes: custom_mir dialect=${dialect} family=${family} active=${activeLabel} ${features.join(' ')}
#![feature(custom_mir, core_intrinsics)]
#![allow(internal_features)]
#![allow(dead_code, unused_assignments, unused_variables, unused_mut)]

use core::intrinsics::mir::*;
use core::ptr::{addr_of, addr_of_mut};

#[repr(u8)]
enum MirEnum {
    Empty = 0,
    One(i32) = 1,
    Pair(i32, u32) = 2,
    Mixed(u16, bool) = 3,
}

#[repr(C)]
#[derive(Clone, Copy)]
union PodWord {
    as_u32: u32,
    as_i32: i32,
    as_bytes: [u8; 4],
    as_halves: [u16; 2],
}

${primary.code}

${secondary.code}
${familyModSection}
pub fn show() {
    let inputs: [(i32, u32, bool); ${cases.length}] = [
${caseLines.join('\n')}
    ];
    let mut checksum: u64 = 0xcbf29ce484222325_u64;
    let mut i: usize = 0;
    while i < inputs.len() {
        let (a, b, flag) = inputs[i];
        let r1 = mir_kernel_primary(a, b, flag);
        let r2 = mir_helper_checked(a, b as i32, b);
        checksum = checksum.wrapping_mul(0x100000001b3_u64) ^ r1 ^ r2.rotate_left(13);
        println!("case={} r1={:016x} r2={:016x}", i, r1, r2);
        i += 1;
    }${familyCallSection}
    println!("seed=${seed} checksum={:016x}", checksum);
}
`;
}

function parseCli(argv) {
  let seed = null;
  let dialect = 'mixed';
  let family = 'all';
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help') {
      console.log(
        'Usage: node scripts/fuzz/gen-custom-mir.mjs <seed> [--dialect mixed|runtime|built] [--family all|core|rc|aliasing|unsize|traits]',
      );
      process.exit(0);
    } else if (arg === '--dialect' && i + 1 < argv.length) {
      dialect = argv[++i];
    } else if (arg.startsWith('--dialect=')) {
      dialect = arg.slice('--dialect='.length);
    } else if (arg === '--family' && i + 1 < argv.length) {
      family = argv[++i];
    } else if (arg.startsWith('--family=')) {
      family = arg.slice('--family='.length);
    } else if (seed === null && /^\d+$/.test(arg)) {
      seed = Number.parseInt(arg, 10);
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }
  if (seed === null) seed = 0;
  if (!VALID_DIALECTS.includes(dialect)) {
    throw new Error(`invalid --dialect '${dialect}'; expected ${VALID_DIALECTS.join('|')}`);
  }
  if (!VALID_FAMILIES.includes(family)) {
    throw new Error(`invalid --family '${family}'; expected ${VALID_FAMILIES.join('|')}`);
  }
  return { seed, dialect, family };
}

if (process.argv[1] && import.meta.url === `file://${path.resolve(process.argv[1])}`) {
  try {
    const { seed, dialect, family } = parseCli(process.argv.slice(2));
    process.stdout.write(generateCustomMirProgram(seed, dialect, family));
  } catch (err) {
    console.error(`gen-custom-mir.mjs: ${err.message}`);
    process.exit(2);
  }
}
