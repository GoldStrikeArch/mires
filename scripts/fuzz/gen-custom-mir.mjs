#!/usr/bin/env node
/**
 * Rustlantis-style UB-free `#![feature(custom_mir)]` MIR differential fuzzer generator.
 *
 * Usage:
 *   node scripts/fuzz/gen-custom-mir.mjs <seed> [--dialect mixed|runtime|built]
 *
 * Emits a self-contained, strictly UB-free Rust program exposing `pub fn show()`
 * (compatible with `scripts/fuzz/shrink.mjs` and `oracle/standalone-diff/cases/`).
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

export function generateCustomMirProgram(seed, dialect = 'mixed') {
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

  const caseLines = cases.map((c) => `        (${c.a}_i32, ${c.b}_u32, ${c.flag}),`);
  const features = [...primary.features, ...secondary.features];

  return `// Custom-MIR differential fuzz case: seed=${seed} dialect=${dialect}
// Axes: custom_mir dialect=${dialect} ${features.join(' ')}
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
    }
    println!("seed=${seed} checksum={:016x}", checksum);
}
`;
}

function parseCli(argv) {
  let seed = null;
  let dialect = 'mixed';
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help') {
      console.log('Usage: node scripts/fuzz/gen-custom-mir.mjs <seed> [--dialect mixed|runtime|built]');
      process.exit(0);
    } else if (arg === '--dialect' && i + 1 < argv.length) {
      dialect = argv[++i];
    } else if (arg.startsWith('--dialect=')) {
      dialect = arg.slice('--dialect='.length);
    } else if (seed === null && /^\d+$/.test(arg)) {
      seed = Number.parseInt(arg, 10);
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }
  if (seed === null) seed = 0;
  if (!['mixed', 'runtime', 'built'].includes(dialect)) {
    throw new Error(`invalid --dialect '${dialect}'; expected mixed|runtime|built`);
  }
  return { seed, dialect };
}

if (process.argv[1] && import.meta.url === `file://${path.resolve(process.argv[1])}`) {
  try {
    const { seed, dialect } = parseCli(process.argv.slice(2));
    process.stdout.write(generateCustomMirProgram(seed, dialect));
  } catch (err) {
    console.error(`gen-custom-mir.mjs: ${err.message}`);
    process.exit(2);
  }
}
