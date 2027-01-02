globalThis.__rt._tv_ctors = [Uint8Array,Int8Array,Uint16Array,Int16Array,Uint32Array,Int32Array,Float32Array,Float64Array];

// Allocation provides a byte layout before the element type is known. Keep
// ownership and retyping metadata on the backing storage so aliases see the
// same layout and can detect use after free.
globalThis.__rt._blocks = {
  get: (buf) => (buf != null ? buf[_blk] : undefined),
  has: (buf) => buf != null && buf[_blk] !== undefined,
  set(buf, meta) { buf[_blk] = meta; return this; },
  delete: (buf) => {
    if (buf == null || buf[_blk] === undefined) return false;
    buf[_blk] = undefined;
    return true;
  },
};
const _blk = Symbol("mires.blk");
globalThis.__rt._blk = typeof _blk === "symbol" ? _blk : Symbol("mires.blk");
// Mark freed buffers directly via a symbol property instead of a WeakSet:
// a WeakSet insert per free cost allocation-heavy programs ~1/3 of runtime.
globalThis.__rt._freed = Symbol("mires.freed");
let _has_freed_ta = false;
globalThis.__rt._retyped = Symbol("mires.retyped");
let _has_retyped = false;
let _has_typed_blocks = false;
// Stack arrays reached through `MaybeUninit<u8>` need the same one-time scale
// bookkeeping without becoming heap blocks. In particular, `_put` must not
// attach heap ownership metadata to values stored in sort scratch space.
globalThis.__rt._uninit_blocks = new WeakMap();

globalThis.__rt._blk_get = (buf) => (buf != null ? buf[_blk] : undefined);

// _heap_block(buf): the block record for a buffer, or undefined if it is not
// one. A freed block is a refusal rather than a miss: the mistake is worth
// naming.
globalThis.__rt._heap_block = (buf) => {
  const block = globalThis.__rt._blk_get(buf);
  if (block !== undefined) return block;
  if (buf != null && buf[globalThis.__rt._freed] === true) {
    throw __rt.abort_error(new Error(
      "mires: this pointer names a heap block that has been freed",
    ));
  }
  return undefined;
};

// _retype(p, block, size, mk): the heap arm of `unscale`.
//
// Asking for the size the block already holds is the common case and is free --
// `RawVecInner` stores its buffer as a `*mut u8` and casts it back on every
// single access, so this runs once per element read. Asking for a *different*
// size is the retype, and it is allowed only while the block is fresh, only
// from an offset that lands on an element. Uninitialized trailing bytes remain
// outside the complete-element view; the allocation retains its full byte size.
// Zeroed partial elements stay unsupported because their byte values need storage.
// Split-region `(typed prefix + trailing byte metadata)` heap allocations
// (e.g. `hashbrown::raw::RawTable<T>` where `[pad .. ctrl_offset)` holds typed
// buckets `T` and `[ctrl_offset .. end)` holds 1-byte control tags).
// Only activates when `[0 .. splitEnd)` is provably unwritten (`undefined`) and
// `[splitEnd .. raw.length)` already holds written byte metadata, preserving
// fail-closed refusal on ordinary retypes (`guard_heap_retype`, `367`, `370`).
globalThis.__rt._rg = 1;
globalThis.__rt._pod_reinterp = { on: false };
globalThis.__rt._set_pod_reinterp = (flag) => { globalThis.__rt._pod_reinterp.on = !!flag; };
globalThis.__rt._region_of = null;
globalThis.__rt._region_find_at = (block, byteOff) => {
  const regs = block.regions;
  if (regs === undefined) return undefined;
  for (let i = 0; i < regs.length; i++) {
    const r = regs[i];
    if (byteOff >= r.start && byteOff < r.end) return r;
  }
  return undefined;
};
globalThis.__rt._region_dealloc = (block, active) => {
  const regs = block.regions;
  for (let i = 0; i < regs.length; i++) {
    const rb = regs[i].buf;
    if (rb !== active && rb !== block.raw) {
      if (Array.isArray(rb)) rb.length = 0;
      else _has_freed_ta = true;
      rb[globalThis.__rt._freed] = true;
      if (_has_minted_addrs && globalThis.__rt._addrs.has(rb)) globalThis.__rt._addr_release(rb);
    }
  }
  block.regions = undefined;
};

// _region_get_or_create(block, raw, byteOff, size, kind, cl, ind1, minBytes):
// Multi-region mixed-width heap block allocator & lookup (supports `ThinBox`,
// upward/downward bump arenas like `bumpalo`, `ThinVec`, `RawTable`, emptied
// buffer reuse, and fully-initialized POD scalar reinterpretation).
globalThis.__rt._region_get_or_create = (block, raw, byteOff, size, kind, cl, ind1, minBytes, sv) => {
  if (
    block.fresh || block.zeroed || block.uninit || block.hdr !== undefined ||
    typeof byteOff !== "number" || byteOff < 0 || byteOff > block.bytes || size < 1
  ) {
    return undefined;
  }
  const reqMin = minBytes !== undefined ? minBytes : size;
  if (byteOff + reqMin > block.bytes) return undefined;
  const active = block.typed !== undefined ? block.typed : raw;
  const mkReg = (start, end, byteBase, es, buf, rCl, rSk, rInd1) =>
    ({ start, end, byteBase, es, buf, addrBuf: active, block, cl: rCl, sk: rSk, ind1: rInd1 });
  let regs = block.regions;
  let splitReg = null;
  if (regs === undefined) {
    const es = block.es;
    regs = [];
    if (Array.isArray(active)) {
      const len = active.length;
      for (let i = 0; i < len;) {
        while (i < len && active[i] === undefined) i++;
        if (i >= len) break;
        const s = i;
        while (i < len && active[i] !== undefined) i++;
        regs.push(mkReg(s * es, i * es, 0, es, active, block.cl, block.sk, !!block.ind1));
      }
    } else if (ArrayBuffer.isView(active)) {
      regs.push(mkReg(0, active.length * es, 0, es, active, block.cl, block.sk, false));
    }
    if (block.split !== undefined) {
      const sp = block.split;
      splitReg = mkReg(sp.pad, sp.end, sp.pad, sp.es, sp.buf, sp.cl, sp.es === 1 ? "u8" : undefined, false);
      let ins = regs.length;
      for (let k = 0; k < regs.length; k++) {
        if (regs[k].start >= splitReg.start) { ins = k; break; }
      }
      regs.splice(ins, 0, splitReg);
    }
  }
  if (regs.length === 0 && byteOff < block.es) return undefined;
  const reqEnd = byteOff + (reqMin > 0 ? reqMin : size);
  for (let i = 0; i < regs.length; i++) {
    const r = regs[i];
    if (byteOff >= r.start && (byteOff < r.end || (byteOff === r.end && reqMin === 0))) {
      if (
        r.es === size &&
        (byteOff - r.byteBase) % size === 0 &&
        (kind === undefined || r.sk === undefined || r.sk === kind) &&
        (!ind1 || r.ind1 || r.es === 1)
      ) {
        if (cl !== undefined && r.cl === undefined) {
          r.cl = cl;
          if (r === splitReg && block.split.cl === undefined) block.split.cl = cl;
        }
        if (kind !== undefined && r.sk === undefined) r.sk = kind;
        if (ind1) r.ind1 = true;
        return { $b: r.buf, $o: (byteOff - r.byteBase) / size };
      }
    }
    if (r.end <= byteOff || r.start >= reqEnd) continue;
    // Overlap between existing region `r` and `[byteOff, reqEnd)`:
    // 1. Check whether every overlapping slot in `r` is unwritten (`undefined`).
    if (Array.isArray(r.buf)) {
      const ovLo = Math.max(0, Math.floor((Math.max(byteOff, r.start) - r.byteBase) / r.es));
      const ovHi = Math.min(r.buf.length, Math.ceil((Math.min(reqEnd, r.end) - r.byteBase) / r.es));
      let anyWritten = false;
      for (let k = ovLo; k < ovHi; k++) {
        if (r.buf[k] !== undefined) { anyWritten = true; break; }
      }
      if (!anyWritten) {
        const rStartIdx = Math.floor((r.start - r.byteBase) / r.es);
        const rEndIdx = Math.ceil((r.end - r.byteBase) / r.es);
        let leftHi = ovLo;
        while (leftHi > rStartIdx && r.buf[leftHi - 1] === undefined) leftHi--;
        let rightLo = ovHi;
        while (rightLo < rEndIdx && r.buf[rightLo] === undefined) rightLo++;
        const hasLeft = leftHi > rStartIdx;
        const hasRight = rightLo < rEndIdx;
        if (!hasLeft && !hasRight) { regs.splice(i--, 1); continue; }
        if (hasLeft && !hasRight) { r.end = r.byteBase + leftHi * r.es; continue; }
        if (!hasLeft) { r.start = r.byteBase + rightLo * r.es; continue; }
        const rightReg = mkReg(r.byteBase + rightLo * r.es, r.end, r.byteBase, r.es, r.buf, r.cl, r.sk, r.ind1);
        r.end = r.byteBase + leftHi * r.es;
        regs.splice(i + 1, 0, rightReg);
        continue;
      }
    }
    // 2. Written overlap: allow POD scalar byte reinterpretation ONLY when every overlapping
    //    element in the existing scalar region is initialized (`allDefined`), keeping partially
    //    initialized retypes (such as `guard_heap_retype`) fail-closed.
    if (
      size > 1 && kind !== undefined && r.sk !== undefined &&
      byteOff >= r.start && reqEnd <= r.end &&
      sv !== undefined &&
      globalThis.__rt._bv !== null && globalThis.__rt._bv.region_scalar !== undefined &&
      (ArrayBuffer.isView(r.buf) || globalThis.__rt._pod_reinterp.on || (globalThis.__rt._w2 !== null && globalThis.__rt._w2.pod_reinterpret))
    ) {
      let allDefined = true;
      if (Array.isArray(r.buf)) {
        const sIdx = Math.floor((byteOff - r.byteBase) / r.es);
        const eIdx = Math.ceil((reqEnd - r.byteBase) / r.es);
        for (let k = sIdx; k < eIdx; k++) {
          if (r.buf[k] === undefined) { allDefined = false; break; }
        }
      }
      if (allDefined) return globalThis.__rt._bv.region_scalar(r, byteOff, size, kind, sv);
    }
    return undefined;
  }
  // No written overlap! Carve a new disjoint region up to the next region's start.
  let maxEnd = block.bytes;
  let insertAt = regs.length;
  for (let i = 0; i < regs.length; i++) {
    if (regs[i].start >= byteOff) { maxEnd = regs[i].start; insertAt = i; break; }
  }
  if (byteOff + reqMin > maxEnd) return undefined;
  const count = Math.floor((maxEnd - byteOff) / size);
  if (count <= 0 && reqMin > 0) return undefined;
  if (globalThis.__rt._region_of === null) globalThis.__rt._region_of = new WeakMap();
  if (splitReg !== null) {
    globalThis.__rt._region_of.set(splitReg.buf, splitReg);
    if (globalThis.__rt._split_of !== null) globalThis.__rt._split_of.delete(splitReg.buf);
    block.split = undefined;
  }
  if (block.regions === undefined) block.regions = regs;
  const buf = _tag_view(globalThis.__rt._mk_arr(count));
  const reg = mkReg(byteOff, byteOff + count * size, byteOff, size, buf, cl, kind, !!ind1);
  regs.splice(insertAt, 0, reg);
  globalThis.__rt._region_of.set(buf, reg);
  _has_exotic_blocks = true;
  return { $b: buf, $o: 0 };
};

globalThis.__rt._region_byte = (block, off, len, create) => {
  if (
    block.fresh || block.zeroed || block.uninit || block.hdr !== undefined ||
    typeof off !== "number" || off < 0 || off + len > block.bytes
  ) {
    return undefined;
  }
  const regs = block.regions;
  if (regs !== undefined) {
    for (let i = 0; i < regs.length; i++) {
      const r = regs[i];
      if (r.es === 1 && !r.ind1 && off >= r.start && off + len <= r.end) return r;
    }
  }
  if (!create) return undefined;
  const active = block.typed !== undefined ? block.typed : block.raw;
  if (active === undefined) return undefined;
  const slot = globalThis.__rt._region_get_or_create(block, active, off, 1, "u8", undefined, false, len);
  return slot !== undefined ? globalThis.__rt._region_find_at(block, off) : undefined;
};

globalThis.__rt._split_of = null;
globalThis.__rt._split_init = (raw, block, off, size, cl, minSpan) => {
  // Header + typed tail split (e.g. `thin_vec::ThinVec<T>`):
  // `raw[0]` holds a single `block.es`-byte header at `[0 .. block.es)`, and
  // `[off .. end)` (`off >= block.es`, all `raw[1..]` unwritten) holds `size`-byte elements.
  if (block.es > 1) {
    if (
      block.fresh ||
      block.zeroed ||
      block.uninit ||
      block.hdr !== undefined ||
      block.split !== undefined ||
      !Array.isArray(raw) ||
      typeof off !== "number" ||
      off < block.es ||
      off > block.bytes ||
      size < 1
    ) {
      return undefined;
    }
    for (let i = 1; i < raw.length; i++) {
      if (raw[i] !== undefined) return undefined;
    }
    const pad = size === 1 ? block.es : off;
    const count = Math.floor((block.bytes - pad) / size);
    const buf = _tag_view(globalThis.__rt._mk_arr(count));
    const rawBuf = block.raw !== undefined ? block.raw : raw;
    const sp = { buf, es: size, pad, end: pad + count * size, raw: rawBuf, block, cl, tail: true };
    block.split = sp;
    if (globalThis.__rt._split_of === null) globalThis.__rt._split_of = new WeakMap();
    globalThis.__rt._split_of.set(buf, sp);
    return sp;
  }
  if (
    block.fresh ||
    block.es !== 1 ||
    block.zeroed ||
    block.uninit ||
    block.typed !== undefined ||
    block.hdr !== undefined ||
    !Array.isArray(raw) ||
    typeof off !== "number" ||
    off < 0 ||
    size < 1
  ) {
    return undefined;
  }
  const startScan = off + minSpan;
  if (startScan > raw.length) return undefined;
  for (let i = 0; i < startScan; i++) {
    if (raw[i] !== undefined) return undefined;
  }
  let splitEnd = startScan;
  while (splitEnd < raw.length && raw[splitEnd] === undefined) splitEnd++;
  if (splitEnd >= raw.length || splitEnd < size || (splitEnd - off) % size !== 0) {
    return undefined;
  }
  const count = Math.floor(splitEnd / size);
  const pad = splitEnd - count * size;
  if (count <= 0 || off < pad) return undefined;
  const buf = _tag_view(globalThis.__rt._mk_arr(count));
  const sp = { buf, es: size, pad, end: splitEnd, raw, block, cl };
  block.split = sp;
  if (globalThis.__rt._split_of === null) globalThis.__rt._split_of = new WeakMap();
  globalThis.__rt._split_of.set(buf, sp);
  return sp;
};

globalThis.__rt._split_tail_byte = (block, off, len, create) => {
  if (
    block.es <= 1 ||
    block.fresh ||
    block.zeroed ||
    block.uninit ||
    block.hdr !== undefined ||
    typeof off !== "number" ||
    off < block.es ||
    off + len > block.bytes
  ) {
    return undefined;
  }
  if (block.split !== undefined) {
    const sp = block.split;
    if (sp.tail === true && sp.es === 1 && off >= sp.pad && off + len <= sp.end) return sp;
    return undefined;
  }
  if (!create) return undefined;
  const active = block.typed !== undefined ? block.typed : block.raw;
  if (active === undefined) return undefined;
  return globalThis.__rt._split_init(active, block, block.es, 1, undefined, 0);
};

globalThis.__rt._split_copy_pair = (dst, src, count) => {
  if (
    globalThis.__rt._split_of === null ||
    dst === null || src === null ||
    typeof dst !== "object" || typeof src !== "object" ||
    dst.$s !== undefined || src.$s !== undefined ||
    typeof dst.$o !== "number" || typeof src.$o !== "number"
  ) {
    return undefined;
  }
  const sBlk = globalThis.__rt._blk_get(src.$b);
  if (sBlk === undefined || sBlk.split === undefined) return undefined;
  const sp = sBlk.split;
  if (
    src.$o < sp.pad ||
    src.$o + count > sp.end ||
    count % sp.es !== 0 ||
    (src.$o - sp.pad) % sp.es !== 0
  ) {
    return undefined;
  }
  const dBlk = globalThis.__rt._blk_get(dst.$b);
  if (dBlk === undefined || dBlk.es !== 1 || dBlk.typed !== undefined || dBlk.hdr !== undefined) {
    return undefined;
  }
  let dp = dBlk.split;
  if (dp === undefined) {
    dp = globalThis.__rt._split_init(dst.$b, dBlk, dst.$o, sp.es, sp.cl, count);
    if (dp === undefined) return undefined;
  }
  if (
    dp.es !== sp.es ||
    dst.$o < dp.pad ||
    dst.$o + count > dp.end ||
    (dst.$o - dp.pad) % dp.es !== 0
  ) {
    return undefined;
  }
  return {
    dst: { $b: dp.buf, $o: (dst.$o - dp.pad) / dp.es },
    src: { $b: sp.buf, $o: (src.$o - sp.pad) / sp.es },
    count: count / sp.es,
    cl: sp.cl,
  };
};

// Sentinel collapsing to `null` whenever none of `alloc`, `alloc_zeroed`, or
// `unscale_uninit` is reachable, pruning fresh/zeroed heap retype paths.
globalThis.__rt._fresh_blks = 1;
globalThis.__rt._retype = (p, block, size, mk, kind, cl, sv) => {
  const raw = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(p.$b) : p.$b;
  const fromBv = raw !== p.$b;
  const isRaw = block.typed !== undefined && raw !== block.typed;
  const active = block.typed !== undefined ? block.typed : raw;
  const same = block.es === size && block.regions === undefined;
  if (same && (globalThis.__rt._fresh_blks === null || !(block.fresh && block.zeroed))) {
    if (cl !== undefined && block.cl === undefined) block.cl = cl;
    if (isRaw || fromBv || (globalThis.__rt._bv === null && size > 1 && p.$o !== 0)) {
      if (size > 1 && p.$o !== 0) {
        if (p.$o % size !== 0) {
          return {
            $b: globalThis.__rt._unscale_refuse_view(
              active,
              p.$o,
              size,
              size,
              false,
              "mires: byte offset " + p.$o + " is not a multiple of " + size + ", so it does not name an element",
            ),
            $o: 0,
          };
        }
        return { $b: active, $o: p.$o / size };
      }
      return { $b: active, $o: p.$o };
    }
    return p;
  }
  if (!same) {
    if (globalThis.__rt._fresh_blks === null || !block.fresh) {
      if (globalThis.__rt._blocks !== null) {
        if (!fromBv && block.es === 1 && size > 1 && typeof p.$o === "number" && block.regions === undefined) {
          if (block.split !== undefined) {
            const sp = block.split;
            if (sp.es === size && p.$o >= sp.pad && p.$o <= sp.end && (p.$o - sp.pad) % size === 0) {
              if (cl !== undefined && sp.cl === undefined) sp.cl = cl;
              return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
            }
          } else if (p.$o >= size) {
            const sp = globalThis.__rt._split_init(raw, block, p.$o, size, cl, 0);
            if (sp !== undefined) {
              return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
            }
          }
        }
        if (block.es > 1 && size >= 1 && typeof p.$o === "number" && block.regions === undefined) {
          const byteOff = (fromBv || isRaw || p.$s !== undefined) ? p.$o : p.$o * block.es;
          if (block.split !== undefined && block.split.tail === true) {
            const sp = block.split;
            if (sp.es === size && byteOff >= sp.pad && byteOff <= sp.end && (byteOff - sp.pad) % size === 0) {
              if (cl !== undefined && sp.cl === undefined) sp.cl = cl;
              return { $b: sp.buf, $o: (byteOff - sp.pad) / size };
            }
          } else if (block.split === undefined && byteOff >= block.es) {
            const sp = globalThis.__rt._split_init(active, block, byteOff, size, cl, 0);
            if (sp !== undefined) {
              return { $b: sp.buf, $o: (byteOff - sp.pad) / size };
            }
          }
        }
      }
      if (globalThis.__rt._rg !== null && typeof p.$o === "number") {
        const byteOff = (fromBv || isRaw || p.$s !== undefined) ? p.$o : p.$o * block.es;
        const regSlot = globalThis.__rt._region_get_or_create(block, raw, byteOff, size, kind, cl, undefined, undefined, sv);
        if (regSlot !== undefined) return regSlot;
      }
      throw __rt.abort_error(new Error("mires: this heap block already holds " + block.es + "-byte elements, so it cannot be read as " + size + "-byte ones"));
    }
    if (globalThis.__rt._fresh_blks !== null && block.zeroed && block.bytes % size !== 0) throw __rt.abort_error(new Error("mires: a heap block of " + block.bytes + " bytes is not a whole number of " + size + "-byte elements"));
  }
  if (globalThis.__rt._fresh_blks !== null) {
    const byte_off = isRaw || fromBv ? p.$o : p.$o * block.es;
    if (byte_off % size !== 0) {
      if (!block.zeroed && byte_off > 0 && globalThis.__rt._rg !== null) {
        block.fresh = false;
        const regSlot = globalThis.__rt._region_get_or_create(block, raw, byte_off, size, kind, cl, undefined, undefined, sv);
        if (regSlot !== undefined) return regSlot;
        block.fresh = true;
      }
      throw __rt.abort_error(new Error("mires: byte offset " + byte_off + " is not a multiple of " + size + ", so it does not name an element"));
    }
    if (block.zeroed && typeof mk !== "function") {
      throw __rt.abort_error(new Error("mires: a zeroed heap block cannot be read as " + size + "-byte elements, because this backend cannot spell a zero one"));
    }
    const length = Math.floor(block.bytes / size);
    // Zeroed TypedArray backing (`alloc_zeroed` -> `Uint8Array`):
    // - For POD scalar targets >= 64 bytes, create a zero-copy TypedArray over the same OS-zeroed
    //   ArrayBuffer (O(1), zero fill loop, live byte aliasing).
    // - For non-TypedArray targets (or small < 64B blocks or 1-byte non-zero values like `bool`),
    //   materialize a JS Array and mark `raw[_retyped] = true` so byte reads/writes still fail closed.
    if (ArrayBuffer.isView(raw)) {
      if (same && block.zeroed && raw instanceof Uint8Array && kind === "u8") {
        block.sk = "u8";
        if (cl !== undefined) block.cl = cl;
        block.fresh = false;
        block.zeroed = false;
        return fromBv ? { $b: raw, $o: byte_off } : p;
      }
      const Ctor = block.zeroed && raw instanceof Uint8Array && kind !== undefined &&
          (same ? kind === "i8" : (block.bytes >= 64 && globalThis.__rt._is_le))
        ? globalThis.__rt._pod_ta_ctor(kind)
        : null;
      if (Ctor !== null) {
        const typed = new Ctor(raw.buffer, raw.byteOffset, length);
        block.raw = raw; block.typed = typed; block.es = size;
        _has_typed_blocks = true;
        block.sk = kind;
        if (cl !== undefined) block.cl = cl;
        block.fresh = false;
        block.zeroed = false;
        if (globalThis.__rt._uninit_blocks !== null && block.uninit) {
          globalThis.__rt._uninit_blocks.set(typed, block);
        } else {
          typed[_blk] = block;
          if (_has_minted_addrs) {
            const base = globalThis.__rt._addrs.get(raw);
            if (base !== undefined) {
              globalThis.__rt._addrs.set(typed, base);
              const k = globalThis.__rt._addrHeap.get(raw);
              if (k !== undefined) { globalThis.__rt._addrHeap.set(typed, k); globalThis.__rt._addrHeap.delete(raw); }
            }
          }
        }
        return { $b: typed, $o: byte_off / size };
      }
      const typed = globalThis.__rt._mk_arr(length);
      raw[globalThis.__rt._retyped] = true;
      _has_retyped = true;
      block.raw = raw; block.typed = typed; block.es = size;
      _has_typed_blocks = true;
      if (kind !== undefined) block.sk = kind;
      if (cl !== undefined) block.cl = cl;
      if (globalThis.__rt._uninit_blocks !== null && block.uninit) {
        globalThis.__rt._uninit_blocks.set(typed, block);
      } else {
        typed[_blk] = block;
        if (_has_minted_addrs) {
          const base = globalThis.__rt._addrs.get(raw);
          if (base !== undefined) {
            globalThis.__rt._addrs.set(typed, base);
            const k = globalThis.__rt._addrHeap.get(raw);
            if (k !== undefined) { globalThis.__rt._addrHeap.set(typed, k); globalThis.__rt._addrHeap.delete(raw); }
          }
        }
      }
      block.fresh = false;
      if (block.zeroed) {
        for (let i = 0; i < length; i++) {
          const v = mk();
          typed[i] = v;
          if (v !== null && typeof v === "object" && !block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(v, { $b: typed, $o: i });
        }
      } else if (block.bytes === size && mk != null) {
        const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
        if (shell !== null && typeof shell === "object") {
          typed[0] = shell;
          if (!block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(shell, { $b: typed, $o: 0 });
        }
      }
      return { $b: typed, $o: byte_off / size };
    }
    let target = active;
    if (!same) {
      if (globalThis.__rt._bv === null) {
        if (length <= raw.length) raw.length = length;
        else for (let i = raw.length; i < length; i++) raw.push(undefined);
        block.es = size;
        if (kind !== undefined) block.sk = kind;
        if (cl !== undefined) block.cl = cl;
        target = raw;
        if (!block.zeroed && block.bytes === size && mk != null) {
          const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
          if (shell !== null && typeof shell === "object") {
            raw[0] = shell;
            if (!block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(shell, { $b: raw, $o: 0 });
          }
        }
      } else {
        const typed = globalThis.__rt._mk_arr(length);
        raw.length = 0;
        block.raw = raw; block.typed = typed; block.es = size;
        _has_typed_blocks = true;
        if (kind !== undefined) block.sk = kind;
        if (cl !== undefined) block.cl = cl;
        if (globalThis.__rt._uninit_blocks !== null && block.uninit) {
          globalThis.__rt._uninit_blocks.set(typed, block);
        } else {
          typed[_blk] = block;
          if (_has_minted_addrs) {
            const base = globalThis.__rt._addrs.get(raw);
            if (base !== undefined) {
              globalThis.__rt._addrs.set(typed, base);
              const k = globalThis.__rt._addrHeap.get(raw);
              if (k !== undefined) { globalThis.__rt._addrHeap.set(typed, k); globalThis.__rt._addrHeap.delete(raw); }
            }
          }
        }
        target = typed;
        if (!block.zeroed && block.bytes === size && mk != null) {
          const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
          if (shell !== null && typeof shell === "object") {
            typed[0] = shell;
            if (!block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(shell, { $b: typed, $o: 0 });
          }
        }
      }
    } else {
      if (cl !== undefined && block.cl === undefined) block.cl = cl;
      if (!block.zeroed && block.bytes === size && mk != null && target[0] === undefined) {
        const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
        if (shell !== null && typeof shell === "object") {
          target[0] = shell;
          if (!block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(shell, { $b: target, $o: 0 });
        }
      }
    }
    block.fresh = false;
    if (block.zeroed) {
      for (let i = 0; i < length; i++) {
        const v = mk();
        target[i] = v;
        if (v !== null && typeof v === "object" && !block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(v, { $b: target, $o: i });
      }
    }
    return !fromBv && !isRaw && (same || (globalThis.__rt._bv === null && byte_off === 0)) ? p : { $b: target, $o: byte_off / size };
  }
  return p;
};

// unscale_uninit(p, size, mk): the `MaybeUninit<u8>` storage form of
// `unscale`. Rust also uses aligned stack byte arrays as scratch storage and
// casts them to `MaybeUninit<T>`. The union at the source proves that no value
// is observed through the old element shape, so the array may acquire an
// element scale exactly once.
globalThis.__rt.unscale_uninit = (p, size, mk, cl) => {
  if (typeof p === "number" || p === null || typeof p !== "object" || p.$s !== undefined) {
    return globalThis.__rt.unscale(p, size, mk, cl);
  }
  const raw = globalThis.__rt._bv !== null && p.$b !== null && p.$b !== undefined
    ? globalThis.__rt._bv.unwrap_buf(p.$b)
    : p.$b;
  let block = globalThis.__rt._heap_block(raw);
  if (block === undefined) {
    if (!Array.isArray(raw) && !ArrayBuffer.isView(raw)) {
      throw __rt.abort_error(new Error(
        "mires: uninitialized storage does not have an array backing buffer",
      ));
    }
    block = globalThis.__rt._uninit_blocks.get(raw);
    if (block === undefined) {
      block = {
        bytes: raw.length,
        es: 1,
        fresh: true,
        zeroed: false,
        uninit: true,
      };
      globalThis.__rt._uninit_blocks.set(raw, block);
    }
  }
  return globalThis.__rt._retype(p, block, size, mk, undefined, cl);
};

// retype(p, size, mk): the fill half of `unscale`, for a cast that needs no
// re-keying because the element size did not change.
//
// The identity for every pointer that is not a **fresh zeroed heap block**. That
// block is the one case a same-size cast still has to act on: a block is born
// byte granular, so a one byte element is read at the size the block already
// has, and the zero bytes `alloc_zeroed` left are not the zero of every one byte
// type. `vec![false; n]` is the whole of it.
globalThis.__rt.retype = (p, size, mk) => {
  if (globalThis.__rt._blocks !== null && globalThis.__rt._fresh_blks !== null && p !== null && typeof p === "object" && p.$s === undefined) {
    const raw = globalThis.__rt._bv !== null && p.$b !== null && p.$b !== undefined
      ? globalThis.__rt._bv.unwrap_buf(p.$b)
      : p.$b;
    const block = globalThis.__rt._heap_block(raw);
    if (block !== undefined && block.fresh && block.zeroed) {
      return globalThis.__rt._retype(p, block, size, mk);
    }
  }
  return p;
};

// retype_rc(p, header_mk, tail_es, len): the block RESHAPE, which is what an
// `Rc<[T]>` or an `Arc<str>` allocates.
//
// Such a block is a header plus a run of elements -- `RcInner<[T]>` is
// `{ strong, weak, value: [T] }` -- and a JavaScript array holds one element
// type. So the block is laid out as
//
//   [ <the header record>, t0, t1, ..., t(len-1) ]
//
// element 0 being the header and the tail starting at index 1, and the side
// table remembers where the tail starts as `hdr`. Every `{ buf, off }` the
// pointer model already builds then works on the tail unchanged: it is an
// ordinary slice at offset 1.
//
// The fat pointer retains the start of the whole block and the tail metadata.
//
// TWO ARRIVAL STATES, because `alloc` reaches this from two directions:
//
//   * `allocate_for_slice` casts the fresh `*mut u8` to a `*mut T` FIRST, so the
//     block has already been uniformly retyped to `tail_es` and `p` is a slot
//     (or a fat slice) at offset 0;
//   * `allocate_for_ptr_in` goes through `with_metadata_of`, so the block is
//     still byte granular and `p` is the `*mut u8` it was allocated as.
//
// Both are accepted, and both are a reshape of a block nothing has written yet.
// That is the invariant, and it is CHECKED rather than assumed: the retype-once
// rule becomes "at most one uniform retype, plus at most one struct reshape
// while provably unwritten", and "provably unwritten" here means every element
// really is `undefined`.
globalThis.__rt.retype_rc = (p, header_mk, tail_es, len) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && typeof p === "number" && (p | 0) < 0) {
    return { $p: p >>> 0, $m: len };
  }
  if (p !== null && typeof p === "object" && p.$b !== null && typeof p.$b === "object" && "$b" in p.$b) {
    p = p.$b;
  }
  const fb = globalThis.__rt._extract_field_back(p);
  if (fb !== undefined && fb.$fp !== undefined && globalThis.__rt._boxes !== null && typeof fb.$fp === "object") {
    const fval = fb.$fp[fb.$fk];
    const fslot =
      fval !== null && fval !== undefined && typeof fval === "object"
        ? globalThis.__rt._boxes.get(fval)
        : undefined;
    if (fslot !== undefined && fslot.$f === 1 && fslot.$bo !== undefined && fslot.$bo === -fb.$bo) {
      let parentSlot = globalThis.__rt._boxes.get(fb.$fp);
      if (parentSlot === undefined) {
        const b = [fb.$fp];
        if (globalThis.__rt._boxed !== null) {
          globalThis.__rt._boxed.add(b);
          _has_boxed = true;
        }
        parentSlot = { $b: b, $o: 0 };
      }
      p = parentSlot;
    }
  }
  const unscaleP = (slot) =>
    slot !== null &&
    typeof slot === "object" &&
    slot.$s !== undefined &&
    typeof slot.$o === "number" &&
    slot.$s > 0 &&
    slot.$o % slot.$s === 0
      ? { $b: slot.$b, $o: slot.$o / slot.$s }
      : slot;
  let buf = p === null || typeof p !== "object" ? null : p.$b;
  while (buf !== null && buf !== undefined && typeof buf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(buf);
      if (u !== buf) {
        buf = u;
        continue;
      }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(buf);
      if (pv !== undefined) {
        buf = pv.buf;
        continue;
      }
    }
    if (globalThis.__rt._unscale_refuse_of !== null) {
      const ur = globalThis.__rt._unscale_refuse_of.get(buf);
      if (ur !== undefined) {
        const rawOff = typeof p.$o === "number" ? ur.off + p.$o * ur.size : ur.off;
        p = ur.origScale !== undefined
          ? { $b: ur.buf, $o: rawOff, $s: ur.origScale }
          : { $b: ur.buf, $o: rawOff };
        buf = ur.buf;
        continue;
      }
    }
    break;
  }
  if (buf === null || buf === undefined) {
    throw __rt.abort_error(new Error(
      "mires: a pointer with no buffer cannot be reshaped into a " +
        "header plus an unsized tail",
    ));
  }
  if (globalThis.__rt._blocks !== null) {
    const block = globalThis.__rt._heap_block(buf);
    if (block === undefined) {
      return { $p: unscaleP(p), $m: len };
    }
    const active = block.typed !== undefined ? block.typed : buf;
    // Already reshaped. `RcInner` is cast back out of its `*mut u8` more than
    // once on the way through `Rc::from_raw`-shaped code, and reshaping a block
    // twice would throw its header away.
    if (block.hdr !== undefined) {
      if (block.es !== tail_es) {
        throw __rt.abort_error(new Error(
          "mires: this heap block holds a tail of " + block.es +
            "-byte elements, so it cannot be read as one of " + tail_es +
            "-byte ones",
        ));
      }
      return { $p: { $b: active, $o: 0 }, $m: len };
    }
    // Sized `RcInner`/`ArcInner` already initialized in place (e.g. `Rc::from_raw(Rc::into_raw(rc))`
    // after unsizing `Rc<ZstWrap<[u32; 0]>> -> Rc<ZstWrap<[u32]>>`): keep the live record intact.
    if (!block.fresh && !block.zfill && !ArrayBuffer.isView(active)) {
      const up = unscaleP(p);
      const idx = typeof up.$o === "number" ? up.$o : 0;
      const existing = active[idx];
      if (existing !== null && existing !== undefined && typeof existing === "object") {
        return { $p: { $b: active, $o: idx }, $m: len };
      }
    }
    if (header_mk === null || header_mk === undefined) {
      throw __rt.abort_error(new Error(
        "mires: this backend cannot spell the header of a struct with " +
          "an unsized tail, so its block cannot be reshaped",
      ));
    }
    let target = active;
    if (
      ((block.zeroed && block.fresh) ||
        (block.zfill && block.es === 1 && Array.isArray(active) && active.every((e) => e === 0))) &&
      (ArrayBuffer.isView(active) || Array.isArray(active))
    ) {
      // Fresh `alloc_zeroed` byte buffer (or default `Allocator::allocate_zeroed` `alloc` +
      // full-block `write_bytes(0)`): convert to `[header, 0, ..., 0]` without rejecting the
      // zeroed bytes as user writes.
      block.zfill = false;
      const nextLen = tail_es === 0 ? 1 : 1 + len;
      target = globalThis.__rt._mk_arr(nextLen);
      for (let i = 1; i < nextLen; i++) target[i] = 0;
      if (active !== target) {
        if (ArrayBuffer.isView(active)) {
          active[globalThis.__rt._retyped] = true;
          _has_retyped = true;
        } else {
          active.length = 0;
        }
        target[_blk] = block;
        block.raw = active;
        block.typed = target;
        if (globalThis.__rt._addr_on_transfer !== null) {
          globalThis.__rt._addr_on_transfer(active, target, tail_es);
        }
      }
    } else if (ArrayBuffer.isView(active)) {
      throw __rt.abort_error(new Error(
        "mires: this heap block has already been typed as a numeric array, so it " +
          "cannot be reshaped into a header plus an unsized tail",
      ));
    } else {
      for (let i = 0; i < active.length; i++) {
        if (active[i] !== undefined) {
          throw __rt.abort_error(new Error(
            "mires: this heap block has already been written, so it " +
              "cannot be reshaped into a header plus an unsized tail",
          ));
        }
      }
      const nextLen = tail_es === 0 ? 1 : 1 + len;
      if (nextLen <= target.length) target.length = nextLen;
      else for (let i = target.length; i < nextLen; i++) target.push(undefined);
    }
    const hdr = header_mk();
    target[0] = hdr;
    block.es = tail_es;
    block.hdr = 1;
    block.fresh = false;
    const slot = { $b: target, $o: 0 };
    if (hdr !== null && typeof hdr === "object" && globalThis.__rt._boxes !== null) {
      globalThis.__rt._boxes.set(hdr, slot);
    }
    return { $p: slot, $m: len };
  }
  return { $p: unscaleP(p), $m: len };
};

// Unsized structs retain their metadata while crossing the raw/reference ABI.
// Remember the exact slot so a reborrow returns to the same allocation.
// Lazily initializes an indirect aggregate field of a `union` when switching
// variants via a sub-field write (e.g. `node.links.free.next = ...` in `hashlink`).
globalThis.__rt.union_field = (u, key, isArr) => {
  let v = Object.prototype.hasOwnProperty.call(u, key) ? u[key] : undefined;
  if (v === undefined) {
    for (const k in u) {
      if (k !== key && Object.prototype.hasOwnProperty.call(u, k)) {
        globalThis.__rt._set_prop(u, k, undefined);
      }
    }
    v = isArr ? [] : {};
    globalThis.__rt._set_prop(u, key, v);
  }
  return v;
};

globalThis.__rt.tail_ref = (p) => {
  const slot = p.$p;
  if (slot === null || typeof slot !== "object" || slot.$s !== undefined) {
    return { $p: slot, $m: p.$m };
  }
  let record = slot.$b[slot.$o];
  if (record === undefined) {
    record = {};
    slot.$b[slot.$o] = record;
  }
  if (globalThis.__rt._boxes !== null && record !== null && typeof record === "object") {
    globalThis.__rt._boxes.set(record, slot);
  }
  return { $p: record, $m: p.$m };
};
globalThis.__rt.tail_raw = (p) => ({
  $p:
    p.$p !== null &&
    typeof p.$p === "object" &&
    !(p.$p.$b !== undefined && p.$p.$o !== undefined)
      ? globalThis.__rt.box(p.$p)
      : p.$p,
  $m: p.$m,
});

// A sized-to-unsized coercion leaves the tail in a record field. An allocated
// unsized struct keeps it after the header. Both return the original storage.
globalThis.__rt.tail_slice = (record, key, len, bo, es) => {
  if (record === null || typeof record !== "object") {
    return globalThis.__rt.slice_from_parts(record, len);
  }
  if (record.$b !== undefined && record.$o !== undefined && record.$s !== undefined) {
    const shifted =
      bo !== undefined && bo > 0
        ? { $b: record.$b, $o: record.$o + bo, $s: record.$s }
        : record;
    return globalThis.__rt.slice_from_parts(shifted, len);
  }
  const slot = globalThis.__rt._boxes.get(record);
  let sbuf = slot === undefined ? undefined : slot.$b;
  while (sbuf !== null && sbuf !== undefined && typeof sbuf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(sbuf);
      if (u !== sbuf) {
        sbuf = u;
        continue;
      }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(sbuf);
      if (pv !== undefined) {
        sbuf = pv.buf;
        continue;
      }
    }
    break;
  }
  const block = sbuf === undefined || sbuf === null ? undefined : globalThis.__rt._heap_block(sbuf);
  if (block !== undefined && block.hdr !== undefined) {
    const active = block.typed !== undefined ? block.typed : sbuf;
    return { $b: active, $o: slot.$o + block.hdr, $l: len };
  }
  const tail = record[key];
  if (tail === undefined && len === 0) {
    return { $b: globalThis.__rt._field_view(record, key, bo, true), $o: 0, $l: 0 };
  }
  if (tail !== null && typeof tail === "object" && globalThis.__rt._boxes !== null) {
    const offBo = bo !== undefined ? bo : 0;
    const ps = block !== undefined ? block.es : (es !== undefined ? offBo + len * es : undefined);
    globalThis.__rt._track_field(
      record,
      key,
      offBo,
      ps,
      slot,
    );
  }
  return { $b: tail, $o: 0, $l: len };
};
globalThis.__rt.tail_slice_raw = (p, key, bo, es) => {
  const slot = p.$p;
  if (slot === null || typeof slot !== "object") {
    return globalThis.__rt.slice_from_parts(slot, p.$m);
  }
  if (slot.$s !== undefined) {
    const shifted =
      bo !== undefined && bo > 0
        ? { $b: slot.$b, $o: slot.$o + bo, $s: slot.$s }
        : slot;
    return globalThis.__rt.slice_from_parts(shifted, p.$m);
  }
  let sbuf = slot.$b;
  while (sbuf !== null && sbuf !== undefined && typeof sbuf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(sbuf);
      if (u !== sbuf) {
        sbuf = u;
        continue;
      }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(sbuf);
      if (pv !== undefined) {
        sbuf = pv.buf;
        continue;
      }
    }
    break;
  }
  const block = sbuf === undefined || sbuf === null ? undefined : globalThis.__rt._heap_block(sbuf);
  if (block !== undefined && block.hdr !== undefined) {
    const active = block.typed !== undefined ? block.typed : sbuf;
    return { $b: active, $o: slot.$o + block.hdr, $l: p.$m };
  }
  const rec = slot.$b[slot.$o];
  const tail = rec !== null && typeof rec === "object" ? rec[key] : rec;
  if (tail === undefined && p.$m === 0) {
    if (block !== undefined) {
      const off = bo !== undefined ? bo : block.es;
      const sc = globalThis.__rt.scale(slot, block.es);
      return typeof sc === "number"
        ? { $b: (sc + off) >>> 0, $o: 0, $l: 0 }
        : { $b: sc.$b, $o: sc.$o + off, $s: sc.$s, $l: 0 };
    }
    if (rec !== null && typeof rec === "object") {
      return { $b: globalThis.__rt._field_view(rec, key, bo, true), $o: 0, $l: 0 };
    }
    return globalThis.__rt.slice_from_parts(slot, 0);
  }
  if (
    tail !== null &&
    typeof tail === "object" &&
    globalThis.__rt._boxes !== null &&
    bo !== undefined
  ) {
    const ps = block !== undefined ? block.es : (es !== undefined ? bo + p.$m * es : undefined);
    globalThis.__rt._track_field(
      rec,
      key,
      bo,
      ps,
      slot,
    );
  }
  return { $b: tail, $o: 0, $l: p.$m };
};

// _register(buf, bytes, zeroed, es, sk, ind1, cl): a new block, and the pointer to its start.
// Always initializes every metadata property unconditionally in one fixed order so all block
// records share a single monomorphic hidden class even after `_retype`/`realloc` mutations.
globalThis.__rt._register = (buf, bytes, zeroed, es, sk, ind1, cl, align) => {
  const hasEs = es !== undefined;
  buf[_blk] = {
    bytes: bytes,
    es: hasEs ? es : 1,
    fresh: !hasEs,
    zeroed: zeroed,
    sk: sk,
    ind1: !!ind1,
    nb1: 0,
    cl: cl,
    typed: undefined,
    raw: undefined,
    split: undefined,
    regions: undefined,
    hdr: undefined,
    sv: undefined,
    svk: undefined,
    sv2: undefined,
    svk2: undefined,
    svp: undefined,
    pbv: undefined,
    pbvSig: undefined,
    zfill: false,
    align: align > 16 ? align : 16,
  };
  return { $b: buf, $o: 0 };
};

// alloc(size, align): `__rust_alloc`. Returns a plain byte-granular array;
// `_retype` allocates a distinct typed array on first wider cast so pre-retype
// `*mut u8` and post-retype `*mut T` pointers stay unambiguous with zero Proxy.
//
// A zero sized allocation never reaches here: `Layout` of a ZST is handled in
// `alloc` itself, which hands back a dangling pointer.
globalThis.__rt.alloc = (size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.all_raw) {
    return globalThis.__rt._w2.alloc(size, align);
  }
  if (size > 0x2000000 || !Number.isFinite(size)) return 0;
  let buf;
  try {
    buf = globalThis.__rt._mk_arr(size);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, size, false, undefined, undefined, undefined, undefined, align);
};

// alloc_zeroed(size, align): `__rust_alloc_zeroed`. Allocates an OS-zeroed
// `Uint8Array(size)` (O(1) zeroing, 1 byte/elem, avoiding V8's 2^27 JSArray cap
// and double-zeroing); `_retype` creates a zero-copy TypedArray over the same
// `ArrayBuffer` for POD scalar buffers >= 64 bytes or materializes a JS Array
// for non-TypedArray types (`bool`, structs, refs).
globalThis.__rt.alloc_zeroed = (size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.all_raw) {
    return globalThis.__rt._w2.alloc_zeroed(size, align);
  }
  let buf;
  try {
    buf = new Uint8Array(size);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, size, true, undefined, undefined, undefined, undefined, align);
};

// alloc_raw_u8(size, align) / alloc_raw_u8_zeroed(size, align): `__rust_alloc`
// and `__rust_alloc_zeroed` for raw allocations proven to hold only numeric
// scalar/byte data (never JS objects, bools, or World-1 pointers). Backing with
// a byte-granular `Uint8Array` lets `_scalar_view` construct zero-copy native
// TypedArray views instead of `_arr_scalar_proxy` Proxies and enables native
// `Uint8Array.set()` / `fill()`.
globalThis.__rt.alloc_raw_u8 = (size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.all_raw) {
    return globalThis.__rt._w2.alloc(size, align);
  }
  let buf;
  try {
    buf = new Uint8Array(size);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, size, false, 1, "u8", undefined, undefined, align);
};

globalThis.__rt.alloc_raw_u8_zeroed = (size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.all_raw) {
    return globalThis.__rt._w2.alloc_zeroed(size, align);
  }
  let buf;
  try {
    buf = new Uint8Array(size);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, size, false, 1, "u8", undefined, undefined, align);
};

// dealloc(ptr, size, align): `__rust_dealloc`. The block is unregistered and
// poisoned: emptying the array makes every stale pointer into it read
// `undefined` rather than the value it used to hold, and the `_freed` mark turns
// a later cast through that pointer into a refusal that says so. Its synthetic
// address, if it was ever asked for, goes back to the free list (`addr`).
globalThis.__rt.dealloc = (p, size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      globalThis.__rt._w2.dealloc(w2Addr, size, align);
      return;
    }
  }
  let buf = null;
  let block;
  if (
    p !== null && typeof p === "object" &&
    p.$pr === undefined && p.$pv === undefined &&
    (buf = p.$b) != null &&
    (!_has_views || buf[globalThis.__rt._view_sym] === undefined)
  ) {
    block = globalThis.__rt._blk_get(buf);
  }
  if (block === undefined) {
    buf = _dealloc_unwrap(p);
    block = buf === null ? undefined : globalThis.__rt._blk_get(buf);
    if (block === undefined) {
      throw __rt.abort_error(new Error("mires: this pointer does not name a live heap block, so it cannot be deallocated"));
    }
  }
  const active = block.typed !== undefined ? block.typed : buf;
  buf[_blk] = undefined;
  if (block.raw !== undefined) {
    block.raw[_blk] = undefined;
    if (Array.isArray(block.raw)) block.raw.length = 0;
    else _has_freed_ta = true;
    block.raw[globalThis.__rt._freed] = true;
  }
  if (globalThis.__rt._split_of !== null && block.split !== undefined) {
    block.split.buf.length = 0;
    block.split.buf[globalThis.__rt._freed] = true;
    if (_has_minted_addrs && globalThis.__rt._addrs.has(block.split.buf)) globalThis.__rt._addr_release(block.split.buf);
  }
  if (globalThis.__rt._region_of !== null && block.regions !== undefined) {
    globalThis.__rt._region_dealloc(block, active);
  }
  block.sv = undefined;
  block.svk = undefined;
  block.sv2 = undefined;
  block.svk2 = undefined;
  block.svp = undefined;
  if (block.typed !== undefined) block.typed[_blk] = undefined;
  if (_has_minted_addrs && globalThis.__rt._addrs.has(active)) globalThis.__rt._addr_release(active);
  if (globalThis.__rt._flatten_view_of !== null && Array.isArray(active) && active.length === 1) {
    globalThis.__rt._flatten_dealloc(active);
  }
  if (Array.isArray(active)) active.length = 0;
  else _has_freed_ta = true;
  active[globalThis.__rt._freed] = true;
};
globalThis.__rt._flatten_dealloc = (active) => {
  const inner = active[0];
  if (inner !== null && typeof inner === "object") {
    const fv = globalThis.__rt._flatten_view_of.get(inner);
    if (fv !== undefined && fv.buf === active) {
      if (Array.isArray(inner)) inner.length = 0;
      else _has_freed_ta = true;
      inner[globalThis.__rt._freed] = true;
      if (_has_minted_addrs && globalThis.__rt._addrs.has(inner)) globalThis.__rt._addr_release(inner);
    }
  }
};
function _dealloc_unwrap(p) {
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p);
  }
  while (p !== null && typeof p === "object" && (p.$pr !== undefined || p.$pv !== undefined)) {
    p = p.$pv !== undefined ? p.$pv : p.$pr;
  }
  let buf = p === null || typeof p !== "object" ? null : p.$b;
  while (buf != null && typeof buf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(buf);
      if (u !== buf) { buf = u; continue; }
    }
    if (globalThis.__rt._chunk_view_of !== null) {
      const cv = globalThis.__rt._chunk_view_of.get(buf);
      if (cv !== undefined) { buf = cv.buf; continue; }
    }
    if (globalThis.__rt._pod_elem_view_of !== null) {
      const pev = globalThis.__rt._pod_elem_view_of.get(buf);
      if (pev !== undefined) { buf = pev.buf; continue; }
    }
    if (globalThis.__rt._pod_unelem_of !== null) {
      const pub = globalThis.__rt._pod_unelem_of.get(buf);
      if (pub !== undefined) { buf = pub.buf; continue; }
    }
    if (globalThis.__rt._pod_unbyte_of !== null) {
      const ub = globalThis.__rt._pod_unbyte_of.get(buf);
      if (ub !== undefined) { buf = ub.buf; continue; }
    }
    if (globalThis.__rt._flatten_view_of !== null) {
      const fv = globalThis.__rt._flatten_view_of.get(buf);
      if (fv !== undefined) { buf = fv.buf; continue; }
    }
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(buf);
      if (ev !== undefined) { buf = ev.buf; continue; }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(buf);
      if (pv !== undefined) { buf = pv.buf; continue; }
    }
    if (globalThis.__rt._sign_view_of !== null) {
      const sv = globalThis.__rt._sign_view_of.get(buf);
      if (sv !== undefined) { buf = sv; continue; }
    }
    if (globalThis.__rt._scalar_view_of !== null) {
      const sc = globalThis.__rt._scalar_view_of.get(buf);
      if (sc !== undefined) { buf = sc.buf; continue; }
    }
    if (globalThis.__rt._split_of !== null) {
      const sp = globalThis.__rt._split_of.get(buf);
      if (sp !== undefined) { buf = sp.raw; continue; }
    }
    if (globalThis.__rt._region_of !== null) {
      const reg = globalThis.__rt._region_of.get(buf);
      if (reg !== undefined) { buf = reg.addrBuf; continue; }
    }
    break;
  }
  return buf;
}

globalThis.__rt.realloc = (p, size, align, new_size) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      return globalThis.__rt._w2.realloc(w2Addr, size, align, new_size);
    }
  }
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p);
  }
  let wasScaled = p !== null && typeof p === "object" && (p.$s !== undefined || p.$pv !== undefined);
  while (p !== null && typeof p === "object" && (p.$pr !== undefined || p.$pv !== undefined)) {
    p = p.$pv !== undefined ? p.$pv : p.$pr;
  }
  let buf = p === null || typeof p !== "object" ? null : p.$b;
  while (buf != null && typeof buf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(buf);
      if (u !== buf) { buf = u; continue; }
    }
    if (globalThis.__rt._chunk_view_of !== null) {
      const cv = globalThis.__rt._chunk_view_of.get(buf);
      if (cv !== undefined) { buf = cv.buf; continue; }
    }
    if (globalThis.__rt._pod_elem_view_of !== null) {
      const pev = globalThis.__rt._pod_elem_view_of.get(buf);
      if (pev !== undefined) { wasScaled = true; buf = pev.buf; continue; }
    }
    if (globalThis.__rt._pod_unelem_of !== null) {
      const pub = globalThis.__rt._pod_unelem_of.get(buf);
      if (pub !== undefined) { buf = pub.buf; continue; }
    }
    if (globalThis.__rt._pod_unbyte_of !== null) {
      const ub = globalThis.__rt._pod_unbyte_of.get(buf);
      if (ub !== undefined) { buf = ub.buf; continue; }
    }
    if (globalThis.__rt._flatten_view_of !== null) {
      const fv = globalThis.__rt._flatten_view_of.get(buf);
      if (fv !== undefined) { wasScaled = true; buf = fv.buf; continue; }
    }
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(buf);
      if (ev !== undefined) { buf = ev.buf; continue; }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(buf);
      if (pv !== undefined) { buf = pv.buf; continue; }
    }
    if (globalThis.__rt._scalar_view_of !== null) {
      const sc = globalThis.__rt._scalar_view_of.get(buf);
      if (sc !== undefined) { buf = sc.buf; continue; }
    }
    break;
  }
  const block = buf === null ? undefined : globalThis.__rt._heap_block(buf);
  if (block === undefined) {
    throw __rt.abort_error(new Error("mires: this pointer does not name a live heap block, so it cannot be reallocated"));
  }
  const isTail = block.split !== undefined && block.split.tail === true;
  if (isTail) {
    const sp = block.split;
    if (new_size < sp.pad || (new_size - sp.pad) % sp.es !== 0) {
      throw __rt.abort_error(new Error("mires: a heap block of " + new_size + " bytes is not a whole number of " + sp.es + "-byte elements"));
    }
  } else if (new_size % block.es !== 0) {
    throw __rt.abort_error(new Error("mires: a heap block of " + new_size + " bytes is not a whole number of " + block.es + "-byte elements"));
  }
  const active = block.typed !== undefined ? block.typed : buf;
  if (ArrayBuffer.isView(active)) {
    const newLen = new_size / block.es;
    const oldRaw = block.raw;
    let nextRaw = oldRaw;
    let nextActive;
    try {
      if (oldRaw !== undefined && oldRaw instanceof Uint8Array && block.typed === active && active.buffer === oldRaw.buffer) {
        nextRaw = new Uint8Array(new_size);
        nextActive = new active.constructor(nextRaw.buffer, 0, newLen);
      } else {
        nextActive = new active.constructor(newLen);
      }
    } catch (e) {
      if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
      throw globalThis.__rt.abort_error(e);
    }
    nextActive.set(active.length <= newLen ? active : active.subarray(0, newLen));
    active[_blk] = undefined;
    nextActive[_blk] = block;
    if (nextRaw !== oldRaw) {
      oldRaw[_blk] = undefined;
      oldRaw[globalThis.__rt._freed] = true;
      nextRaw[_blk] = block;
      block.raw = nextRaw;
    }
    if (block.typed === active) block.typed = nextActive;
    block.bytes = new_size;
    block.sv = undefined;
    block.svk = undefined;
    block.sv2 = undefined;
    block.svk2 = undefined;
    block.svp = undefined;
    if (_has_minted_addrs && globalThis.__rt._addrs.has(active)) globalThis.__rt._addr_release(active);
    active[globalThis.__rt._freed] = true;
    _has_freed_ta = true;
    if (wasScaled || p.$s !== undefined) {
      if (globalThis.__rt._bv === null && p.$o === 0) return { $b: nextActive, $o: 0 };
      let raw = block.raw;
      if (raw === undefined) {
        raw = [];
        block.raw = raw;
        block.typed = nextActive;
        _has_typed_blocks = true;
        raw[_blk] = block;
      }
      return { $b: raw, $o: p.$o };
    }
    if (oldRaw !== undefined && p.$b === oldRaw) return { $b: nextRaw, $o: p.$o };
    return { $b: nextActive, $o: p.$o };
  }
  if (isTail) {
    const sp = block.split;
    const newCount = Math.floor((new_size - sp.pad) / sp.es);
    const nextActiveLen = Math.max(1, Math.floor(new_size / block.es));
    if (newCount > 0x2000000 || nextActiveLen > 0x2000000) return 0;
    block.bytes = new_size;
    if (newCount <= sp.buf.length) sp.buf.length = newCount;
    else for (let i = sp.buf.length; i < newCount; i++) sp.buf.push(undefined);
    sp.end = sp.pad + newCount * sp.es;
    if (nextActiveLen <= active.length) active.length = nextActiveLen;
    else for (let i = active.length; i < nextActiveLen; i++) active.push(undefined);
  } else {
    const nextLen = new_size / block.es;
    if (nextLen > 0x2000000) return 0;
    block.bytes = new_size;
    if (nextLen <= active.length) active.length = nextLen;
    else for (let i = active.length; i < nextLen; i++) active.push(undefined);
  }
  if (_has_minted_addrs && globalThis.__rt._addrs.has(active)) globalThis.__rt._addr_release(active, new_size);
  if (wasScaled || p.$s !== undefined) {
    if (globalThis.__rt._bv === null && p.$o === 0) return { $b: active, $o: 0 };
    let raw = block.raw;
    if (raw === undefined) {
      raw = [];
      block.raw = raw;
      block.typed = active;
      _has_typed_blocks = true;
      raw[_blk] = block;
    }
    return { $b: raw, $o: p.$o };
  }
  return { $b: p.$b, $o: p.$o };
};

// unscale_1_ind(p, mk, rd, wr): casts a byte pointer `*mut u8` to a pointer to
// a 1-byte indirect struct `*mut T` (e.g. `Dummy { _data: u8 }`, `Foo(u8)`).
// Fresh heap allocations (from `Global.allocate` / `alloc_zeroed`) keep or
// materialize a real JS Array of live `T` objects so `&mut T` mutations
// (`Clone::clone_from`, `Drop::drop`, field stores) update elements in place
// instead of mutating detached temporary objects returned by a `pod_view` Proxy.
// Existing byte buffers (`&[u8]`, initialized `Vec<u8>`) fall back to `pod_view`.
globalThis.__rt.unscale_1_ind = (p, mk, rd, wr, tag) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      const live = { $b: globalThis.__rt._w2.live_bytes(), $o: w2Addr & 0x7fffffff };
      if (p !== null && typeof p === "object" && p.$l !== undefined) live.$l = p.$l;
      p = live;
    }
  }
  if (typeof p === "number") {
    return p > 0 && p < 4096 ? globalThis.__rt._dangling(p) : p;
  }
  if (p !== null && typeof p === "object") {
    const wrap = (b, o) => (p.$l !== undefined ? { $b: b, $o: o, $l: p.$l } : { $b: b, $o: o });
    if (p.$b !== null && typeof p.$b === "object" && globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(p.$b);
      if (pv !== undefined) {
        if (tag === 1 && pv.tag === "b2u") {
          if (pv.orig !== undefined) {
            if (p.$o === 0) {
              const orig = pv.orig;
              if (p.$l === orig.$l) return orig;
              const out = { $b: orig.$b, $o: orig.$o };
              if (p.$l !== undefined) out.$l = p.$l;
              if (orig.$bo !== undefined) out.$bo = orig.$bo;
              if (orig.$f !== undefined) out.$f = orig.$f;
              if (orig.$ps !== undefined) out.$ps = orig.$ps;
              if (orig.$pr !== undefined) out.$pr = orig.$pr;
              if (orig.$s !== undefined) out.$s = orig.$s;
              if (orig.$w !== undefined) out.$w = orig.$w;
              if (orig.$es !== undefined) out.$es = orig.$es;
              return out;
            }
          } else {
            return wrap(pv.buf, p.$o);
          }
        }
        const pb = globalThis.__rt._blk_get(pv.buf);
        if (pb !== undefined && (tag === undefined ? pb.ind1 : pb.nb1 === tag)) {
          return wrap(pv.buf, p.$o);
        }
      }
    }
    if (globalThis.__rt._blocks !== null) {
      const rawBuf = globalThis.__rt._bv !== null && p.$b !== null && typeof p.$b === "object"
        ? globalThis.__rt._bv.unwrap_buf(p.$b)
        : p.$b;
      const block = rawBuf !== null && typeof rawBuf === "object"
        ? globalThis.__rt._heap_block(rawBuf)
        : undefined;
      if (tag === undefined && globalThis.__rt._rg !== null && block !== undefined && !block.fresh && typeof p.$o === "number" && (block.regions !== undefined || block.es > 1)) {
        const byteOff = (block.typed !== undefined && rawBuf !== block.typed) || p.$s !== undefined || rawBuf !== p.$b
          ? p.$o
          : p.$o * block.es;
        const regSlot = globalThis.__rt._region_get_or_create(block, rawBuf, byteOff, 1, undefined, undefined, true);
        if (regSlot !== undefined) return p.$l !== undefined ? { $b: regSlot.$b, $o: regSlot.$o, $l: p.$l } : regSlot;
      }
      if (block !== undefined && block.es === 1 && (tag === undefined || typeof wr !== "function")) {
        if (globalThis.__rt._fresh_blks !== null && block.fresh) {
          if (block.zeroed) {
            const res = globalThis.__rt._retype(p, block, 1, mk);
            if (tag === undefined) block.ind1 = true;
            else block.nb1 = tag;
            return p.$l !== undefined && res !== null && typeof res === "object" && res.$l === undefined
              ? { $b: res.$b, $o: res.$o, $l: p.$l }
              : res;
          }
          let hasByte = ArrayBuffer.isView(rawBuf) ||
            (typeof p.$o === "number" && typeof rawBuf[p.$o] === "number");
          if (!hasByte && rawBuf !== null && typeof rawBuf === "object") {
            if (Array.isArray(rawBuf)) {
              for (let i = 0; i < rawBuf.length; i++) {
                if (typeof rawBuf[i] === "number") {
                  hasByte = true;
                  break;
                }
              }
            } else {
              const keys = Object.keys(rawBuf);
              for (let i = 0; i < keys.length; i++) {
                if (typeof rawBuf[keys[i]] === "number") {
                  hasByte = true;
                  break;
                }
              }
            }
          }
          if (!hasByte) {
            block.fresh = false;
            if (tag === undefined) block.ind1 = true;
            else block.nb1 = tag;
            return rawBuf === p.$b ? p : wrap(rawBuf, p.$o);
          }
        } else if (tag === undefined ? block.ind1 : block.nb1 === tag) {
          const active = block.typed !== undefined ? block.typed : rawBuf;
          return active === p.$b ? p : wrap(active, p.$o);
        } else if (tag === undefined && block.split !== undefined && block.split.es === 1 && typeof p.$o === "number" && p.$o >= block.split.pad && p.$o <= block.split.end) {
          return wrap(block.split.buf, p.$o - block.split.pad);
        } else if (tag === undefined && block.split === undefined && typeof p.$o === "number" && p.$o >= 1) {
          const sp = globalThis.__rt._split_init(rawBuf, block, p.$o, 1, undefined, 0);
          if (sp !== undefined) return wrap(sp.buf, p.$o - sp.pad);
        }
      }
    }
  }
  if (tag !== undefined) {
    return globalThis.__rt.pod_view(p, rd, wr, true, tag === 1 ? "u2b" : undefined, tag === 1 ? "b2u" : undefined);
  }
  return globalThis.__rt.pod_view(p, rd, wr);
};

// alloc_error(size, align): `__rust_alloc_error_handler`. Diverging, and there
// is nothing better to do: a JavaScript array does not run out before the
// engine does.
globalThis.__rt.alloc_error = (size, align) => {
  throw __rt.abort_error(new Error(
    "mires: memory allocation of " + size + " bytes failed",
  ));
};

// ---------------------------------------------------------------------------
// Tier A typed managed heap (zero-WeakMap fast path for Global RawVec & Box)
// ---------------------------------------------------------------------------
globalThis.__rt.t_box_new_tracked = (x) => {
  const s = { $b: [x], $o: 0 };
  if (x !== null && typeof x === "object" && globalThis.__rt._boxes !== null) {
    globalThis.__rt._boxes.set(x, s);
  }
  return s;
};

globalThis.__rt.t_box_new_blk = (x, size, sk, ind1, cl) =>
  globalThis.__rt._register([x], size, false, size, sk, ind1, cl);

globalThis.__rt.t_box_new_blk_tracked = (x, size, ind1, cl) => {
  const s = globalThis.__rt._register([x], size, false, size, undefined, ind1, cl);
  if (x !== null && typeof x === "object" && globalThis.__rt._boxes !== null) {
    globalThis.__rt._boxes.set(x, s);
  }
  return s;
};

globalThis.__rt.t_alloc_ta_blk = (cap, k, sk) => {
  const Ctor = globalThis.__rt._tv_ctors[k];
  const es = Ctor.BYTES_PER_ELEMENT;
  if (cap === 0) return globalThis.__rt._dangling(es);
  let buf;
  try {
    buf = new Ctor(cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, cap * es, false, es, sk);
};

globalThis.__rt.t_alloc_arr_blk = (cap, es, align, sk, ind1, cl) => {
  if (cap === 0) return globalThis.__rt._dangling(align);
  if (cap > 0x2000000 || !Number.isFinite(cap)) return 0;
  let buf;
  try {
    buf = globalThis.__rt._mk_arr(cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, cap * es, false, es, sk, ind1, cl);
};

globalThis.__rt.t_alloc_arr = (cap, mk, tracked) => {
  if (cap > 0x2000000 || !Number.isFinite(cap)) return 0;
  let buf;
  try {
    buf = globalThis.__rt._mk_arr(cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  if (cap === 1 && typeof mk === "function") {
    const shell = mk();
    if (shell !== null && typeof shell === "object") {
      buf[0] = shell;
      if (tracked && globalThis.__rt._boxes !== null) {
        globalThis.__rt._boxes.set(shell, { $b: buf, $o: 0 });
      }
    }
  }
  return { $b: buf, $o: 0 };
};

globalThis.__rt.t_alloc_z = (cap, zeroed, mk, tracked) => {
  if (zeroed) {
    if (typeof mk !== "function") {
      throw __rt.abort_error(new Error(
        "mires: a zeroed heap block cannot be initialized for this element type",
      ));
    }
    if (cap > 0x2000000 || !Number.isFinite(cap)) return 0;
    const buf = [];
    for (let i = 0; i < cap; i++) {
      const v = mk();
      buf.push(v);
      if (tracked && v !== null && typeof v === "object" && globalThis.__rt._boxes !== null) {
        globalThis.__rt._boxes.set(v, { $b: buf, $o: i });
      }
    }
    return { $b: buf, $o: 0 };
  }
  if (cap > 0x2000000 || !Number.isFinite(cap)) return 0;
  let buf;
  try {
    buf = globalThis.__rt._mk_arr(cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  if (cap === 1 && mk != null) {
    const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
    if (shell !== null && typeof shell === "object") {
      buf[0] = shell;
      if (tracked && globalThis.__rt._boxes !== null) {
        globalThis.__rt._boxes.set(shell, { $b: buf, $o: 0 });
      }
    }
  }
  return { $b: buf, $o: 0 };
};

globalThis.__rt.t_realloc_ta = (p, old_cap, new_cap, k) => {
  const b = p.$b;
  let next;
  try {
    next = new globalThis.__rt._tv_ctors[k](new_cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  if (ArrayBuffer.isView(b)) {
    next.set(old_cap <= new_cap ? b : b.subarray(0, new_cap));
  } else {
    const n = old_cap < new_cap ? old_cap : new_cap;
    for (let i = 0; i < n; i++) next[i] = b[p.$o + i];
  }
  return { $b: next, $o: 0 };
};

globalThis.__rt.t_realloc_ta_checked = (p, old_cap, new_cap, k) => {
  const b = p.$b;
  if (globalThis.__rt._blocks !== null) {
    const block = globalThis.__rt._blk_get(b);
    if (block !== undefined) {
      const es = globalThis.__rt._tv_ctors[k].BYTES_PER_ELEMENT;
      return globalThis.__rt.realloc(p, old_cap * es, es, new_cap * es);
    }
  }
  let next;
  try {
    next = new globalThis.__rt._tv_ctors[k](new_cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  if (ArrayBuffer.isView(b)) {
    next.set(old_cap <= new_cap ? b : b.subarray(0, new_cap));
    return { $b: next, $o: 0 };
  }
  const n = old_cap < new_cap ? old_cap : new_cap;
  for (let i = 0; i < n; i++) next[i] = b[p.$o + i];
  return { $b: next, $o: 0 };
};

globalThis.__rt.t_realloc_arr = (p, new_cap) => {
  if (new_cap > 0x2000000) return 0;
  const b = p.$b;
  const old_len = b.length;
  if (new_cap <= old_len) {
    b.length = new_cap;
  } else {
    for (let i = old_len; i < new_cap; i++) b.push(undefined);
    if (globalThis.__rt._addr_on_grow !== null) globalThis.__rt._addr_on_grow(b, -1);
  }
  return { $b: b, $o: 0 };
};

globalThis.__rt.t_realloc_arr_checked = (p, old_cap, new_cap, es) => {
  const b = p.$b;
  if (globalThis.__rt._blocks !== null && globalThis.__rt._blk_get(b) !== undefined) {
    return globalThis.__rt.realloc(p, old_cap * es, 1, new_cap * es);
  }
  if (new_cap > 0x2000000) return 0;
  const old_len = b.length;
  if (new_cap <= old_len) {
    b.length = new_cap;
  } else {
    for (let i = old_len; i < new_cap; i++) b.push(undefined);
    if (globalThis.__rt._addr_on_grow !== null) globalThis.__rt._addr_on_grow(b, -1);
  }
  return { $b: b, $o: 0 };
};

globalThis.__rt.t_dealloc_maybe = (p) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      globalThis.__rt._w2.dealloc(w2Addr, 0, 1);
      return;
    }
  }
  if (globalThis.__rt._blocks !== null) {
    if (p !== null && typeof p === "object" && p.$pr === undefined && p.$pv === undefined) {
      const b = p.$b;
      if (b != null && (!_has_views || b[globalThis.__rt._view_sym] === undefined)) {
        if (globalThis.__rt._blk_get(b) !== undefined) globalThis.__rt.dealloc(p, 0, 1);
        return;
      }
    }
    _t_dealloc_maybe_slow(p);
  }
};
function _t_dealloc_maybe_slow(p) {
  if (globalThis.__rt._blocks !== null) {
    const buf = _dealloc_unwrap(p);
    if (buf != null && globalThis.__rt._blk_get(buf) !== undefined) {
      globalThis.__rt.dealloc({ $b: buf, $o: 0 }, 0, 1);
    }
  }
}

// rc_str_from_raw(p): recovers `{ $p, $m }` pointing at `RcInner<str>` or
// `ArcInner<str>` from a fat `*const str` / `*mut str` slice pointer (after
// `Rc::from_raw` / `Weak::from_raw` has already applied `byte_sub(offset)`).
globalThis.__rt.rc_str_from_raw = (p) => {
  if (p !== null && typeof p === "object" && p.$b !== undefined) {
    if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
      const w2Addr = globalThis.__rt._w2.recover_addr(p);
      if (w2Addr !== 0) {
        return { $p: w2Addr, $m: p.$l };
      }
    }
    let buf = p.$b;
    while (buf !== null && buf !== undefined && typeof buf === "object") {
      if (globalThis.__rt._bv !== null) {
        const u = globalThis.__rt._bv.unwrap_buf(buf);
        if (u !== buf) {
          buf = u;
          continue;
        }
      }
      if (globalThis.__rt._pod_view_of !== null) {
        const pv = globalThis.__rt._pod_view_of.get(buf);
        if (pv !== undefined) {
          buf = pv.buf;
          continue;
        }
      }
      break;
    }
    if (buf !== null && typeof buf === "object") {
      if (globalThis.__rt._blocks !== null) {
        const blk = globalThis.__rt._heap_block(buf);
        if (blk !== undefined && blk.hdr !== undefined) {
          const active = blk.typed !== undefined ? blk.typed : buf;
          return { $p: { $b: active, $o: 0 }, $m: p.$l };
        }
      }
      if (p.$l === 0 && globalThis.__rt._dangling_of.has(buf)) {
        return { $p: { $b: buf, $o: 0 }, $m: 0 };
      }
    }
    if (typeof buf === "number") {
      return { $p: buf, $m: p.$l };
    }
  }
  throw globalThis.__rt.abort_error(new Error(
    "mires: `Rc::<str>::from_raw` / `Arc::<str>::from_raw` pointer does not name a live RcInner<str> block",
  ));
};

// rc_str_to_raw(p): casts a fat `*const RcInner<str>` / `*mut RcInner<str>`
// pointer (including dangling `Weak::<str>::new()` sentinels) to a fat
// `*const str` slice `{ $b, $o, $l }`.
globalThis.__rt.rc_str_to_raw = (p) => {
  if (p !== null && typeof p === "object" && p.$p !== undefined) {
    const inner = p.$p;
    if (typeof inner === "number") {
      if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && (inner | 0) < 0) {
        return globalThis.__rt._w2.slice(inner, p.$m);
      }
      return { $b: inner, $o: 0, $l: p.$m };
    }
    if (inner !== null && typeof inner === "object" && inner.$b !== undefined) {
      if (globalThis.__rt._blocks !== null) {
        const blk = globalThis.__rt._blk_get(inner.$b);
        if (blk !== undefined && blk.hdr !== undefined) {
          const active = blk.typed !== undefined ? blk.typed : inner.$b;
          return { $b: active, $o: 1, $l: p.$m };
        }
      }
      return { $b: inner.$b, $o: inner.$o, $l: p.$m };
    }
  }
  throw globalThis.__rt.abort_error(new Error(
    "mires: cannot cast `RcInner<str>` / `ArcInner<str>` pointer to `*const str`",
  ));
};

// Module-local WeakMap and frozen dead-cell singleton for GC-native Rc/Arc/Weak
// raw-pointer recovery and dangling Weak::new() constants without mutating globalThis.
let _rc_raw_map = null;
globalThis.__rt.rc_raw_map = () => _rc_raw_map || (_rc_raw_map = new WeakMap());
globalThis.__rt.rc_raw_get = (p, mode) => {
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p);
  }
  if (p === null || p === undefined || typeof p !== "object") return undefined;
  const H = Object.prototype.hasOwnProperty;
  if (mode === 0) {
    const b = H.call(p, "$b") ? p.$b : undefined;
    if (b === null || b === undefined || typeof b !== "object") return undefined;
    if (H.call(b, "$rc")) return b;
    if (globalThis.__rt._field_view_of !== null) {
      const fv = globalThis.__rt._field_view_of.get(b);
      if (fv !== undefined && fv.obj !== null && typeof fv.obj === "object" && H.call(fv.obj, "$rc")) {
        return fv.obj;
      }
    }
    return b;
  }
  if (mode === 1) {
    if (H.call(p, "$rc")) return p;
    if (H.call(p, "$b") && H.call(p, "$o") && p.$b !== null && typeof p.$b === "object") {
      const u = p.$b[p.$o];
      if (u !== null && u !== undefined && typeof u === "object" && H.call(u, "$rc")) return u;
    }
    return undefined;
  }
  const map = globalThis.__rt.rc_raw_map();
  if (mode === 2) {
    if (H.call(p, "$b") && p.$b !== null && typeof p.$b === "object" && H.call(p.$b, "$rc")) {
      return p.$b;
    }
    let c = map.get(p);
    if (c !== undefined) return c;
    if (H.call(p, "$b") && H.call(p, "$o") && p.$b !== null && typeof p.$b === "object") {
      const u = p.$b[p.$o];
      if (u !== null && u !== undefined && typeof u === "object") {
        c = map.get(u);
        if (c !== undefined) return c;
      }
    }
    return undefined;
  }
  let c = map.get(p);
  if (c !== undefined) return c;
  if (globalThis.__rt._sign_view_of !== null) {
    const sv = globalThis.__rt._sign_view_of.get(p);
    if (sv !== undefined) {
      c = map.get(sv);
      if (c !== undefined) return c;
    }
  }
  const blk = globalThis.__rt._blk_get(p);
  if (blk !== undefined && blk.raw !== undefined) {
    c = map.get(blk.raw);
    if (c !== undefined) return c;
  }
  if (globalThis.__rt._bv !== null) {
    const ub = globalThis.__rt._bv.unwrap_buf(p);
    if (ub !== p && ub !== null && typeof ub === "object") {
      c = map.get(ub);
      if (c !== undefined) return c;
      if (globalThis.__rt._sign_view_of !== null) {
        const sv = globalThis.__rt._sign_view_of.get(ub);
        if (sv !== undefined) {
          c = map.get(sv);
          if (c !== undefined) return c;
        }
      }
    }
  }
  return undefined;
};
let _rc_dead_cell = null;
globalThis.__rt.rc_dead_cell = () =>
  _rc_dead_cell || (_rc_dead_cell = Object.freeze({ $rc: 0, $wc: 0, $v: void 0 }));
globalThis.__rt.rc_bind = (c) => {
  const v = c.$v;
  if (v !== null && typeof v === "object" && globalThis.__rt._boxes !== null) {
    const s = c.$rp || (c.$rp = { $b: c, $o: "$v" });
    globalThis.__rt._boxes.set(v, s);
  }
  return c;
};
function _rc_clone_payload(v, sizedIndirect, cloner) {
  let fresh = v;
  if (sizedIndirect && typeof cloner === "function") {
    fresh = cloner(v);
  }
  if (fresh === v) {
    if (Array.isArray(v)) {
      if (!sizedIndirect && typeof cloner === "function") {
        const len = v.length;
        fresh = [];
        for (let i = 0; i < len; i++) fresh.push(cloner(v[i]));
      } else {
        fresh = v.slice();
      }
      if (!sizedIndirect) v.length = 0;
    } else if (ArrayBuffer.isView(v)) {
      fresh = v.slice();
    } else if (v instanceof Map) {
      fresh = new Map(v);
      v.clear();
    } else if (v instanceof Set) {
      fresh = new Set(v);
      v.clear();
    } else {
      const out = {};
      const keys = Object.keys(v);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        if (k === "__proto__") {
          Object.defineProperty(out, k, {
            value: v[k],
            writable: true,
            enumerable: true,
            configurable: true,
          });
        } else {
          out[k] = v[k];
        }
      }
      fresh = out;
    }
  } else if (!sizedIndirect && Array.isArray(v)) {
    v.length = 0;
  }
  return fresh;
}
globalThis.__rt.rc_detach_clone = (oldCell, sizedIndirect, cloner, bind) => {
  const v = oldCell.$v;
  let fresh = v;
  if (v !== null && typeof v === "object") {
    if (sizedIndirect) {
      if (oldCell.$rp === undefined) oldCell.$rp = { $b: oldCell, $o: "$v" };
    }
    if (oldCell.$tp === undefined) oldCell.$tp = v;
    fresh = _rc_clone_payload(v, sizedIndirect, cloner);
  }
  const nc = { $rc: 1, $wc: 1, $v: fresh };
  if (sizedIndirect && fresh !== null && typeof fresh === "object" && globalThis.__rt._boxes !== null) {
    const oldSlot = globalThis.__rt._boxes.peek(v);
    if (bind || (oldSlot !== undefined && oldSlot.$b === oldCell)) {
      const ns = (nc.$rp = { $b: nc, $o: "$v" });
      globalThis.__rt._boxes.set(fresh, ns);
    }
  }
  return nc;
};
globalThis.__rt.rc_try_take = (c, cloner) => {
  const v = c.$v;
  let out = v;
  if (v !== null && typeof v === "object") {
    if (c.$wc > 1) {
      if (c.$rp === undefined) c.$rp = { $b: c, $o: "$v" };
      if (c.$tp === undefined) c.$tp = v;
      out = _rc_clone_payload(v, true, cloner);
      if (out === v && Array.isArray(v)) out = v.slice();
    } else if (globalThis.__rt._boxes !== null) {
      globalThis.__rt._boxes.delete(v);
    }
  }
  c.$rc = 0;
  c.$v = undefined;
  c.$wc -= 1;
  return out;
};
globalThis.__rt.rc_tombstone = (c) => {
  const v = c.$v;
  if (v !== null && typeof v === "object") {
    if (c.$tp === undefined) c.$tp = v;
    if (Array.isArray(v)) v.length = 0;
  } else if (Array.isArray(c.$tp)) {
    c.$tp.length = 0;
  }
};


