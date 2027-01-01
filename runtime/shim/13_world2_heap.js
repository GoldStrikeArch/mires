// World-2 Fixed-Length Linear ArrayBuffer Heap (`[0x80000000, 0xFFFFFFFF]`).
//
// Strictly uses fixed-length `new ArrayBuffer(cap)` (NEVER ES2024 Resizable
// ArrayBuffer) so V8 TurboFan and JSC FTL stay on fixed-length TypedArray fast
// paths and World-1/World-2 `(Uint8Array, off, len)` slice boundaries stay 100%
// monomorphic with zero overhead.
//
// Allocator: O(1) two-level segregated fit (TLSF `(fl, sl)` bitmap with
// `Math.clz32`) + O(1) boundary-tag coalescing (intrusive doubly-linked free
// list + 4-byte free-block footer + `PREV_FREE` header bit) + compact
// 1-bit-per-8B live-allocation bitmap (`_w2_live`) for deterministic UAF
// detection at any byte offset.
//
// Installed lazily into `globalThis.__rt._w2` ONLY when `_w2_enable` (or any
// `w2_*` / `_w2_*` helper) is reachable; completely tree-shaken out of pure
// World-1 bundles.
globalThis.__rt._w2_enable = (() => {
  const W2_BASE = 2147483648; // 0x80000000
  const W2_MASK = 2147483647; // 0x7FFFFFFF
  const W2_MAX_BYTES = 1073741824; // 1 GiB linear cap (fits safely below 2 GiB)
  const STACK_TOP = 65536; // 64 KiB shadow stack at [64, 65536), multiple of 4096
  const STACK_MIN = 64;
  const HDR_MAGIC = 0x57320000 | 0; // "W2" tag in high 16 bits; low 16 bits hold backPad (0, 8, or 16)
  const STATIC_MAGIC = 0x53540000 | 0; // "ST" tag for permanent non-freeable static blocks (fails validateLiveHeader)
  const HDR_MASK = -65536; // 0xFFFF0000 | 0
  const MIN_BLK = 24; // Minimum physical block size (multiple of 8: hdr + prev + next + footer)
  const FL_COUNT = 25; // fl = 0 (<128B exact 8B steps) + fl = 1..24 (128B .. 1GiB)
  const _w2_buf = Symbol("mires.w2buf");

  let ab = null;
  let u8 = null;
  let i8 = null;
  let i16 = null;
  let u16 = null;
  let i32 = null;
  let u32 = null;
  let f32 = null;
  let f64 = null;
  let dv = null;
  let liveBits = null;
  let liveBytesProxy = null;

  let top = STACK_TOP;
  let dirtyTop = STACK_TOP;
  let sp = STACK_TOP;
  let hasSlices = false;

  // TLSF 2-level bitmap & segregated doubly-linked free lists (100% TypedArray, prototype-safe).
  const tlsfHeads = new Int32Array(FL_COUNT * 16);
  const slBitmap = new Int32Array(FL_COUNT);
  let flBitmap = 0;

  const handles = [undefined];
  const hfree = [];

  const bindBuffer = (nextAb) => {
    ab = nextAb;
    u8 = new Uint8Array(nextAb);
    i8 = new Int8Array(nextAb);
    u8[_w2_buf] = 1;
    i8[_w2_buf] = 1;
    i16 = new Int16Array(nextAb);
    u16 = new Uint16Array(nextAb);
    i32 = new Int32Array(nextAb);
    u32 = new Uint32Array(nextAb);
    f32 = new Float32Array(nextAb);
    f64 = new Float64Array(nextAb);
    dv = new DataView(nextAb);
    const nextLive = new Uint32Array(nextAb.byteLength >>> 8);
    if (liveBits !== null) nextLive.set(liveBits);
    liveBits = nextLive;
    w2.u8 = u8;
    w2.i8 = i8;
    w2.i16 = i16;
    w2.u16 = u16;
    w2.i32 = i32;
    w2.u32 = u32;
    w2.f32 = f32;
    w2.f64 = f64;
    w2.dv = dv;
    w2.live = liveBits;
    globalThis.__rt._w2_u8 = u8;
    globalThis.__rt._w2_i8 = i8;
    globalThis.__rt._w2_i16 = i16;
    globalThis.__rt._w2_u16 = u16;
    globalThis.__rt._w2_i32 = i32;
    globalThis.__rt._w2_u32 = u32;
    globalThis.__rt._w2_f32 = f32;
    globalThis.__rt._w2_f64 = f64;
    globalThis.__rt._w2_dv = dv;
    globalThis.__rt._w2_live = liveBits;
  };

  const ensureInit = () => {
    if (ab === null) {
      bindBuffer(new ArrayBuffer(131072)); // 128 KiB initial fixed-length ArrayBuffer
      w2.active = true;
    }
  };

  const grow = (minBytes) => {
    ensureInit();
    if (minBytes <= ab.byteLength) return;
    let next = ab.byteLength;
    while (next < minBytes) {
      next *= 2;
      if (next > W2_MAX_BYTES) {
        if (minBytes <= W2_MAX_BYTES) {
          next = W2_MAX_BYTES;
          break;
        }
        throw globalThis.__rt.abort_error(
          new Error("mires: World-2 linear ArrayBuffer heap exhausted"),
        );
      }
    }
    let nextAb;
    if (!hasSlices && typeof ab.transfer === "function") {
      nextAb = ab.transfer(next);
    } else {
      nextAb = new ArrayBuffer(next);
      new Uint8Array(nextAb).set(u8);
    }
    bindBuffer(nextAb);
  };

  const setLive = (startOff, endOff) => {
    const g = startOff >>> 3;
    const gEnd = endOff >>> 3;
    let w = g >>> 5;
    const wEnd = gEnd >>> 5;
    const b0 = g & 31;
    const b1 = gEnd & 31;
    if (w === wEnd) {
      if (b0 < b1) liveBits[w] |= (-1 >>> (32 - (b1 - b0))) << b0;
      return;
    }
    if (b0 !== 0) {
      liveBits[w] |= -1 << b0;
      w++;
    }
    while (w < wEnd) liveBits[w++] = -1;
    if (b1 !== 0) liveBits[wEnd] |= -1 >>> (32 - b1);
  };

  const clearLive = (startOff, endOff) => {
    const g = startOff >>> 3;
    const gEnd = endOff >>> 3;
    let w = g >>> 5;
    const wEnd = gEnd >>> 5;
    const b0 = g & 31;
    const b1 = gEnd & 31;
    if (w === wEnd) {
      if (b0 < b1) liveBits[w] &= ~((-1 >>> (32 - (b1 - b0))) << b0);
      return;
    }
    if (b0 !== 0) {
      liveBits[w] &= ~(-1 << b0);
      w++;
    }
    while (w < wEnd) liveBits[w++] = 0;
    if (b1 !== 0) liveBits[wEnd] &= ~(-1 >>> (32 - b1));
  };

  const checkLive = (addr) => {
    const off = addr & W2_MASK;
    if (
      liveBits === null ||
      off >= top ||
      (liveBits[off >>> 8] & (1 << ((off >>> 3) & 31))) === 0
    ) {
      throw globalThis.__rt.abort_error(
        new Error("mires: this pointer names a heap block that has been freed"),
      );
    }
    return addr >>> 0;
  };

  // TLSF bin index `(fl << 4) | sl` for inserting a free block of `size` bytes (multiple of 8 >= 24).
  const binInsert = (size) => {
    if (size < 128) return size >>> 3;
    const msb = 31 - Math.clz32(size);
    return ((msb - 6) << 4) | ((size >>> (msb - 4)) & 15);
  };

  const tlsfInsert = (blk, total) => {
    const bin = binInsert(total);
    const fl = bin >>> 4;
    const sl = bin & 15;
    const head = tlsfHeads[bin];
    i32[blk >>> 2] = total;
    i32[(blk + 4) >>> 2] = 0;
    i32[(blk + 8) >>> 2] = head;
    i32[(blk + total - 4) >>> 2] = total;
    if (head !== 0) i32[(head + 4) >>> 2] = blk;
    tlsfHeads[bin] = blk;
    slBitmap[fl] |= 1 << sl;
    flBitmap |= 1 << fl;
    if (blk + total < top) i32[(blk + total) >>> 2] |= 2;
  };

  const tlsfRemove = (blk) => {
    const total = i32[blk >>> 2] & ~7;
    const prev = i32[(blk + 4) >>> 2];
    const next = i32[(blk + 8) >>> 2];
    const bin = binInsert(total);
    if (prev !== 0) {
      i32[(prev + 8) >>> 2] = next;
    } else {
      tlsfHeads[bin] = next;
      if (next === 0) {
        const fl = bin >>> 4;
        const sl = bin & 15;
        slBitmap[fl] &= ~(1 << sl);
        if (slBitmap[fl] === 0) flBitmap &= ~(1 << fl);
      }
    }
    if (next !== 0) i32[(next + 4) >>> 2] = prev;
  };

  // O(1) search for the smallest TLSF bin guaranteed to satisfy `reqSize` bytes.
  const tlsfFind = (reqSize) => {
    let fl;
    let sl;
    if (reqSize < 128) {
      fl = 0;
      sl = reqSize >>> 3;
    } else {
      const msb0 = 31 - Math.clz32(reqSize);
      const rounded = reqSize + ((1 << (msb0 - 4)) - 1);
      const msb = 31 - Math.clz32(rounded);
      fl = msb - 6;
      if (fl >= FL_COUNT) return 0;
      sl = (rounded >>> (msb - 4)) & 15;
    }
    let slMap = slBitmap[fl] & (-1 << sl);
    if (slMap === 0) {
      const flMap = fl + 1 < FL_COUNT ? flBitmap & (-1 << (fl + 1)) : 0;
      if (flMap === 0) return 0;
      fl = 31 - Math.clz32(flMap & -flMap);
      slMap = slBitmap[fl];
    }
    sl = 31 - Math.clz32(slMap & -slMap);
    return tlsfHeads[(fl << 4) | sl];
  };

  const freeAndCoalesce = (blk, total, prevFree) => {
    if (prevFree) {
      const prevSz = i32[(blk - 4) >>> 2];
      const prevBlk = blk - prevSz;
      tlsfRemove(prevBlk);
      blk = prevBlk;
      total += prevSz;
    }
    const nextBlk = blk + total;
    if (nextBlk < top) {
      const nextHdr = i32[nextBlk >>> 2];
      if ((nextHdr & 1) === 0) {
        tlsfRemove(nextBlk);
        total += nextHdr & ~7;
      }
    }
    if (blk + total === top) {
      top = blk;
      return;
    }
    tlsfInsert(blk, total);
  };

  const allocRaw = (size, align, zeroed) => {
    ensureInit();
    const a = align > 8 ? align : 8;
    if ((a & (a - 1)) !== 0 || a > 268435456) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 allocation alignment must be a power of two <= 256 MiB"),
      );
    }
    const sz = size > 0 ? size : 1;
    const pay = sz <= 16 ? 16 : (sz + 7) & ~7;
    const minTotal = pay + 8;
    const mask = a - 1;

    // O(1) exact-bin head peek (reuses exact-size and already-aligned blocks immediately),
    // falling back to O(1) TLSF bitmap lookup (`minTotal` for 8B align, `pay + a` for over-aligned).
    let cur = 0;
    const exactBin = binInsert(minTotal);
    const exactHead = exactBin < FL_COUNT * 16 ? tlsfHeads[exactBin] : 0;
    if (
      exactHead !== 0 &&
      (i32[exactHead >>> 2] & ~7) >= minTotal &&
      (a === 8 || ((exactHead + 8) & mask) === 0)
    ) {
      cur = exactHead;
    } else {
      cur = tlsfFind(a === 8 ? minTotal : pay + a);
    }

    if (cur !== 0) {
      const curSz = i32[cur >>> 2] & ~7;
      const curEnd = cur + curSz;
      tlsfRemove(cur);
      if (curEnd < top) i32[curEnd >>> 2] &= ~2;
      const aligned = a === 8 ? cur + 8 : (cur + 8 + mask) & ~mask;
      const lead = aligned - 8 - cur;
      let blk = cur;
      let backPad = 0;
      let prevFreeBit = 0;
      if (lead >= MIN_BLK) {
        tlsfInsert(cur, lead);
        blk = aligned - 8;
        prevFreeBit = 2;
      } else if (lead > 0) {
        backPad = lead;
      }
      const usedEnd = aligned + pay;
      const trail = curEnd - usedEnd;
      let total = usedEnd - blk;
      if (trail >= MIN_BLK) {
        tlsfInsert(usedEnd, trail);
      } else if (trail > 0) {
        total += trail;
      }
      i32[blk >>> 2] = total | 1 | prevFreeBit;
      i32[(aligned - 4) >>> 2] = HDR_MAGIC | backPad;
      setLive(aligned, blk + total);
      if (zeroed) u8.fill(0, aligned, aligned + pay);
      return (W2_BASE + aligned) >>> 0;
    }

    // Bump allocation from `top`.
    const oldTop = top;
    const aligned = a === 8 ? oldTop + 8 : (oldTop + 8 + mask) & ~mask;
    const lead = aligned - 8 - oldTop;
    const end = aligned + pay;
    grow(end);
    top = end;
    let blk = oldTop;
    let backPad = 0;
    let prevFreeBit = 0;
    if (lead >= MIN_BLK) {
      tlsfInsert(oldTop, lead);
      blk = aligned - 8;
      prevFreeBit = 2;
    } else if (lead > 0) {
      backPad = lead;
    }
    if (zeroed && aligned < dirtyTop) {
      u8.fill(0, aligned, end < dirtyTop ? end : dirtyTop);
    }
    if (end > dirtyTop) dirtyTop = end;
    const total = end - blk;
    i32[blk >>> 2] = total | 1 | prevFreeBit;
    i32[(aligned - 4) >>> 2] = HDR_MAGIC | backPad;
    setLive(aligned, end);
    return (W2_BASE + aligned) >>> 0;
  };

  // Allocates a permanent, non-freeable immutable byte range inside World-2 linear memory.
  // Uses `STATIC_MAGIC` (distinct from `HDR_MAGIC`) so `w2_dealloc`/`w2_realloc` deterministically
  // fail closed, while keeping the header's allocated bit set (`| 1`) so adjacent frees never
  // coalesce into the static region.
  const staticAlloc = (bytes, align) => {
    ensureInit();
    const a = align > 8 ? align : 8;
    if ((a & (a - 1)) !== 0 || a > 268435456) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 static alignment must be a power of two <= 256 MiB"),
      );
    }
    const len = bytes !== null && bytes !== undefined && typeof bytes.length === "number"
      ? bytes.length >>> 0
      : 0;
    const sz = len > 0 ? len : 1;
    const pay = sz <= 16 ? 16 : (sz + 7) & ~7;
    const mask = a - 1;
    const oldTop = top;
    const aligned = a === 8 ? oldTop + 8 : (oldTop + 8 + mask) & ~mask;
    const lead = aligned - 8 - oldTop;
    const end = aligned + pay;
    grow(end);
    top = end;
    let blk = oldTop;
    let backPad = 0;
    let prevFreeBit = 0;
    if (lead >= MIN_BLK) {
      tlsfInsert(oldTop, lead);
      blk = aligned - 8;
      prevFreeBit = 2;
    } else if (lead > 0) {
      backPad = lead;
    }
    if (aligned < dirtyTop) {
      u8.fill(0, aligned, end < dirtyTop ? end : dirtyTop);
    }
    if (len > 0) u8.set(bytes, aligned);
    if (end > dirtyTop) dirtyTop = end;
    const total = end - blk;
    i32[blk >>> 2] = total | 1 | prevFreeBit;
    i32[(aligned - 4) >>> 2] = STATIC_MAGIC | backPad;
    setLive(aligned, end);
    return (W2_BASE + aligned) >>> 0;
  };

  let vhOff = 0;
  let vhBackPad = 0;
  let vhBlk = 0;
  let vhTotal = 0;

  const validateLiveHeader = (addr, opName) => {
    const off = addr & W2_MASK;
    if (ab === null || off < STACK_TOP + 8 || off >= top || (off & 7) !== 0) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 " + opName + " of a pointer that does not name a live allocation"),
      );
    }
    const hdr1 = i32[(off - 4) >>> 2];
    if ((hdr1 & HDR_MASK) !== HDR_MAGIC) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 " + opName + " of a pointer that does not name a live allocation"),
      );
    }
    const backPad = hdr1 & 0xffff;
    const blk = off - 8 - backPad;
    if (
      (backPad !== 0 && backPad !== 8 && backPad !== 16) ||
      blk < STACK_TOP
    ) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 " + opName + " of a pointer that does not name a live allocation"),
      );
    }
    const hdr0 = i32[blk >>> 2];
    const total = hdr0 & ~7;
    if ((hdr0 & 1) === 0 || total < MIN_BLK || blk + total > top) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 " + opName + " of a pointer that does not name a live allocation"),
      );
    }
    vhOff = off;
    vhBackPad = backPad;
    vhBlk = blk;
    vhTotal = total;
    return hdr0;
  };

  const deallocRaw = (addr, _size, _align) => {
    const hdr0 = validateLiveHeader(addr, "dealloc");
    const off = vhOff;
    const blk = vhBlk;
    const total = vhTotal;
    i32[(off - 4) >>> 2] = 0;
    i32[blk >>> 2] = 0;
    clearLive(off, blk + total);
    freeAndCoalesce(blk, total, (hdr0 & 2) !== 0);
  };

  const reallocRaw = (addr, oldSize, align, newSize) => {
    const hdr0 = validateLiveHeader(addr, "realloc");
    const off = vhOff;
    const backPad = vhBackPad;
    const blk = vhBlk;
    const total = vhTotal;
    const prevFreeBit = hdr0 & 2;
    const avail = total - 8 - backPad;
    const req = newSize > 0 ? newSize : 1;
    const reqPay = req <= 16 ? 16 : (req + 7) & ~7;
    if (reqPay <= avail) {
      const excess = avail - reqPay;
      if (excess >= MIN_BLK) {
        const newEnd = off + reqPay;
        const oldEnd = blk + total;
        clearLive(newEnd, oldEnd);
        i32[blk >>> 2] = (newEnd - blk) | 1 | prevFreeBit;
        freeAndCoalesce(newEnd, excess, false);
      }
      return addr >>> 0;
    }
    const oldEnd = blk + total;
    if (oldEnd === top) {
      const newEnd = off + reqPay;
      grow(newEnd);
      top = newEnd;
      if (newEnd > dirtyTop) dirtyTop = newEnd;
      i32[blk >>> 2] = (newEnd - blk) | 1 | prevFreeBit;
      setLive(oldEnd, newEnd);
      return addr >>> 0;
    }
    const nextHdr = i32[oldEnd >>> 2];
    if ((nextHdr & 1) === 0) {
      const nextSz = nextHdr & ~7;
      if (avail + nextSz >= reqPay) {
        tlsfRemove(oldEnd);
        const mergedEnd = oldEnd + nextSz;
        if (mergedEnd < top) i32[mergedEnd >>> 2] &= ~2;
        const newEnd = off + reqPay;
        const trail = mergedEnd - newEnd;
        let finalEnd = mergedEnd;
        if (trail >= MIN_BLK) {
          tlsfInsert(newEnd, trail);
          finalEnd = newEnd;
        }
        i32[blk >>> 2] = (finalEnd - blk) | 1 | prevFreeBit;
        setLive(oldEnd, finalEnd);
        return addr >>> 0;
      }
    }
    const nextAddr = allocRaw(req, align, false);
    const nextOff = nextAddr & W2_MASK;
    const copyLen = oldSize < req ? oldSize : req;
    const bounded = copyLen < avail ? copyLen : avail;
    if (bounded > 0) u8.copyWithin(nextOff, off, off + bounded);
    // Re-read PREV_FREE after `allocRaw`, which may have allocated the free predecessor.
    const curPrevFree = (i32[blk >>> 2] & 2) !== 0;
    i32[(off - 4) >>> 2] = 0;
    i32[blk >>> 2] = 0;
    clearLive(off, oldEnd);
    freeAndCoalesce(blk, total, curPrevFree);
    return nextAddr;
  };

  const getLiveBytes = () => {
    ensureInit();
    if (liveBytesProxy === null) {
      const vs = globalThis.__rt._view_sym;
      liveBytesProxy = new Proxy([], {
        get(target, prop, receiver) {
          if (prop === _w2_buf || prop === vs) return 1;
          if (prop === "length") return u8.length;
          if (typeof prop === "string") {
            const idx = +prop;
            if (idx === (idx >>> 0) && String(idx) === prop) return u8[idx];
          }
          return Reflect.get(target, prop, receiver);
        },
        set(target, prop, value, receiver) {
          if (typeof prop === "string") {
            const idx = +prop;
            if (idx === (idx >>> 0) && String(idx) === prop) {
              u8[idx] = value & 255;
              return true;
            }
          }
          return Reflect.set(target, prop, value, receiver);
        },
        has(target, prop) {
          if (typeof prop === "string") {
            const idx = +prop;
            if (idx === (idx >>> 0) && String(idx) === prop) return idx < u8.length;
          }
          return Reflect.has(target, prop);
        },
      });
    }
    return liveBytesProxy;
  };

  const recoverAddr = (p) => {
    if (typeof p === "number") {
      return (p | 0) < 0 ? (p >>> 0) : 0;
    }
    if (p === null || typeof p !== "object") return 0;
    let cur = p;
    let extraBytes = 0;
    while (cur !== null && typeof cur === "object" && (cur.$pr !== undefined || cur.$pv !== undefined)) {
      if (cur.$pv !== undefined) {
        if (typeof cur.$o === "number" && typeof cur.$po === "number" && cur.$o !== cur.$po) {
          extraBytes += cur.$o - cur.$po;
        }
        cur = cur.$pv;
      } else {
        if (cur.$s !== undefined && typeof cur.$o === "number") {
          extraBytes += cur.$o;
        }
        cur = cur.$pr;
      }
    }
    if (typeof cur === "number") {
      return (cur | 0) < 0 ? ((cur + extraBytes) >>> 0) : 0;
    }
    if (cur === null || typeof cur !== "object") return 0;
    if (typeof cur.$b === "number") {
      if ((cur.$b | 0) >= 0) return 0;
      const step = cur.$s !== undefined ? 1 : (cur.$es !== undefined ? cur.$es : 1);
      const a = (cur.$b + (typeof cur.$o === "number" ? cur.$o * step : 0) + extraBytes) >>> 0;
      return (a | 0) < 0 ? a : 0;
    }
    let buf = cur.$b;
    let byteOff = typeof cur.$o === "number" ? cur.$o : 0;
    let inB = cur.$s !== undefined;
    let scale = inB ? 1 : (cur.$es !== undefined ? cur.$es : 1);
    while (buf != null && typeof buf === "object") {
      if (buf[_w2_buf] === 1) {
        return (W2_BASE + (inB ? byteOff : byteOff * scale) + extraBytes) >>> 0;
      }
      if (ab !== null && ArrayBuffer.isView(buf) && buf.buffer === ab) {
        const bpe = buf.BYTES_PER_ELEMENT || 1;
        const stride = bpe > 1 ? bpe : scale;
        return (W2_BASE + buf.byteOffset + (inB ? byteOff : byteOff * stride) + extraBytes) >>> 0;
      }
      if (globalThis.__rt._pod_unbyte_of !== null) {
        const ub = globalThis.__rt._pod_unbyte_of.get(buf);
        if (ub !== undefined) {
          byteOff = ub.off + (inB ? byteOff : byteOff * ub.size);
          inB = true;
          scale = 1;
          buf = ub.buf;
          continue;
        }
      }
      if (globalThis.__rt._scalar_view_of !== null) {
        const sc = globalThis.__rt._scalar_view_of.get(buf);
        if (sc !== undefined) {
          byteOff = sc.phase + (inB ? byteOff : byteOff * sc.size);
          inB = true;
          scale = 1;
          buf = sc.buf;
          continue;
        }
      }
      if (globalThis.__rt._sign_view_of !== null) {
        const sv = globalThis.__rt._sign_view_of.get(buf);
        if (sv !== undefined) {
          buf = sv;
          continue;
        }
      }
      if (globalThis.__rt._pod_view_of !== null) {
        const pv = globalThis.__rt._pod_view_of.get(buf);
        if (pv !== undefined) {
          byteOff = (pv.off || 0) + (inB ? byteOff : byteOff * (pv.size || 1));
          inB = true;
          scale = 1;
          buf = pv.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_unelem_of !== null) {
        const pub = globalThis.__rt._pod_unelem_of.get(buf);
        if (pub !== undefined) {
          const subEs =
            pub.buf != null && ArrayBuffer.isView(pub.buf) && pub.buf.BYTES_PER_ELEMENT
              ? pub.buf.BYTES_PER_ELEMENT
              : (pub.count > 0 ? scale / pub.count : scale);
          if (inB) {
            byteOff = pub.off * subEs + byteOff;
          } else {
            byteOff = pub.off + byteOff * pub.count;
            scale = subEs;
          }
          buf = pub.buf;
          continue;
        }
      }
      if (globalThis.__rt._chunk_view_of !== null) {
        const cv = globalThis.__rt._chunk_view_of.get(buf);
        if (cv !== undefined) {
          const cvEs = cv.es !== undefined ? cv.es : (cv.width > 0 ? scale / cv.width : scale);
          if (inB) {
            byteOff = cv.off * cvEs + byteOff;
          } else {
            byteOff = cv.off + byteOff * cv.width;
            scale = cvEs;
          }
          buf = cv.buf;
          continue;
        }
      }
      if (globalThis.__rt._element_view_of !== null) {
        const ev = globalThis.__rt._element_view_of.get(buf);
        if (ev !== undefined) {
          const evEs = ev.es !== undefined ? ev.es : scale;
          if (inB) {
            byteOff = ev.off * evEs + byteOff;
          } else {
            byteOff = ev.off + byteOff;
            scale = evEs;
          }
          buf = ev.buf;
          continue;
        }
        if (_has_boxed && globalThis.__rt._boxed.has(buf)) {
          const held = buf[0];
          if (held !== null && typeof held === "object") {
            const bev = globalThis.__rt._element_view_of.get(held);
            if (bev !== undefined) {
              const evEs = bev.es !== undefined ? bev.es : scale;
              if (inB) {
                byteOff = bev.off * evEs + byteOff;
              } else {
                byteOff = bev.off + byteOff * bev.n;
                scale = evEs;
              }
              buf = bev.buf;
              continue;
            }
          }
        }
      }
      if (globalThis.__rt._bv !== null) {
        const bv = globalThis.__rt._bv.get_bv(buf);
        if (bv !== undefined) {
          if (bv.pr !== undefined) {
            const base = recoverAddr(bv.pr);
            return base !== 0 ? (base + (inB ? byteOff : byteOff * scale) + extraBytes) >>> 0 : 0;
          }
          if (bv.key !== undefined) {
            if (typeof bv.key !== "number") break;
            byteOff = bv.key * bv.size + (inB ? byteOff : byteOff * scale);
          } else {
            byteOff = (bv.bo || 0) + (inB ? byteOff : byteOff * scale);
          }
          inB = true;
          scale = 1;
          buf = bv.buf;
          continue;
        }
        const u = globalThis.__rt._bv.unwrap_buf(buf);
        if (u !== buf) {
          buf = u;
          continue;
        }
      }
      break;
    }
    return 0;
  };

  const copyRaw = (dst, src, count, _clone, _plain, elemSize) => {
    if (count === 0) return;
    const es = elemSize > 1 ? elemSize : 1;
    const bytes = count * es;
    const dAddr = recoverAddr(dst);
    const sAddr = recoverAddr(src);
    const dW2 = dAddr !== 0;
    const sW2 = sAddr !== 0;
    if (dW2 && sW2) {
      const doff = dAddr & W2_MASK;
      const soff = sAddr & W2_MASK;
      if (doff !== soff) u8.copyWithin(doff, soff, soff + bytes);
      return;
    }
    if (dW2 && src !== null && typeof src === "object" && src.$b !== undefined) {
      const doff = dAddr & W2_MASK;
      const sb = src.$b;
      const soff = src.$o;
      if (es === 1) {
        if (sb instanceof Uint8Array && src.$s === undefined) {
          if (bytes <= 32) {
            for (let i = 0; i < bytes; i++) u8[doff + i] = sb[soff + i];
          } else {
            u8.set(soff === 0 && bytes === sb.length ? sb : sb.subarray(soff, soff + bytes), doff);
          }
          return;
        }
        for (let i = 0; i < bytes; i++) u8[doff + i] = sb[soff + i] & 255;
        return;
      }
      if (globalThis.__rt._pod_unbyte_of !== null && sb !== null && typeof sb === "object") {
        const ub = globalThis.__rt._pod_unbyte_of.get(sb);
        if (ub !== undefined && ub.size === es) {
          const sBase = ub.off + soff * es;
          const sRaw = ub.buf;
          if (sRaw instanceof Uint8Array) {
            u8.set(sRaw.subarray(sBase, sBase + bytes), doff);
          } else {
            for (let i = 0; i < bytes; i++) u8[doff + i] = sRaw[sBase + i] & 255;
          }
          return;
        }
      }
      if (
        ArrayBuffer.isView(sb) &&
        !(sb instanceof DataView) &&
        sb.BYTES_PER_ELEMENT === es &&
        src.$s === undefined &&
        globalThis.__rt._is_le
      ) {
        u8.set(new Uint8Array(sb.buffer, sb.byteOffset + soff * es, bytes), doff);
        return;
      }
      for (let i = 0; i < count; i++) {
        const v = sb[soff + i];
        const at = doff + i * es;
        if (es === 2) dv.setUint16(at, v, true);
        else if (es === 4) dv.setUint32(at, v, true);
        else if (es === 8) {
          if (typeof v === "bigint") storeI64((W2_BASE + at) >>> 0, v);
          else dv.setFloat64(at, v, true);
        } else {
          throw globalThis.__rt.abort_error(
            new Error("mires: World-2 copy received an unsupported element stride " + es),
          );
        }
      }
      return;
    }
    if (sW2 && dst !== null && typeof dst === "object" && dst.$b !== undefined) {
      const soff = sAddr & W2_MASK;
      const db = dst.$b;
      const doff = dst.$o;
      if (es === 1) {
        if (db instanceof Uint8Array && dst.$s === undefined) {
          if (bytes <= 32) {
            for (let i = 0; i < bytes; i++) db[doff + i] = u8[soff + i];
          } else {
            db.set(u8.subarray(soff, soff + bytes), doff);
          }
          return;
        }
        for (let i = 0; i < bytes; i++) db[doff + i] = u8[soff + i];
        return;
      }
      if (globalThis.__rt._pod_unbyte_of !== null && db !== null && typeof db === "object") {
        const ub = globalThis.__rt._pod_unbyte_of.get(db);
        if (ub !== undefined && ub.size === es) {
          const dBase = ub.off + doff * es;
          const dRaw = ub.buf;
          if (dRaw instanceof Uint8Array) {
            dRaw.set(u8.subarray(soff, soff + bytes), dBase);
          } else {
            for (let i = 0; i < bytes; i++) dRaw[dBase + i] = u8[soff + i];
          }
          return;
        }
      }
      if (
        ArrayBuffer.isView(db) &&
        !(db instanceof DataView) &&
        db.BYTES_PER_ELEMENT === es &&
        dst.$s === undefined &&
        globalThis.__rt._is_le
      ) {
        new Uint8Array(db.buffer, db.byteOffset + doff * es, bytes).set(
          u8.subarray(soff, soff + bytes),
        );
        return;
      }
      for (let i = 0; i < count; i++) {
        const at = soff + i * es;
        if (es === 2) db[doff + i] = dv.getUint16(at, true);
        else if (es === 4) db[doff + i] = dv.getUint32(at, true);
        else if (es === 8) db[doff + i] = loadI64((W2_BASE + at) >>> 0, false);
        else {
          throw globalThis.__rt.abort_error(
            new Error("mires: World-2 copy received an unsupported element stride " + es),
          );
        }
      }
      return;
    }
    throw globalThis.__rt.abort_error(
      new Error("mires: World-2 copy received an unsupported pointer form"),
    );
  };

  const fillRaw = (dst, byte, count, elemSize) => {
    if (count === 0) return;
    const es = elemSize > 1 ? elemSize : 1;
    const off = dst & W2_MASK;
    u8.fill(byte & 255, off, off + count * es);
  };

  const cmpRaw = (a, b, count) => {
    if (count === 0) return 0;
    const aW2 = typeof a === "number" && (a | 0) < 0;
    const bW2 = typeof b === "number" && (b | 0) < 0;
    if (aW2 && bW2) {
      const aOff = a & W2_MASK;
      const bOff = b & W2_MASK;
      if (aOff === bOff) return 0;
      let i = 0;
      if (count >= 8 && ((aOff | bOff) & 3) === 0) {
        const words = count >>> 2;
        const ai = aOff >>> 2;
        const bi = bOff >>> 2;
        let w = 0;
        while (w < words && u32[ai + w] === u32[bi + w]) w++;
        i = w << 2;
      }
      for (; i < count; i++) {
        const d = u8[aOff + i] - u8[bOff + i];
        if (d !== 0) return d < 0 ? -1 : 1;
      }
      return 0;
    }
    const aOff = aW2 ? a & W2_MASK : a.$o;
    const bOff = bW2 ? b & W2_MASK : b.$o;
    const aBuf = aW2 ? u8 : a.$b;
    const bBuf = bW2 ? u8 : b.$b;
    for (let i = 0; i < count; i++) {
      const d = (aBuf[aOff + i] & 255) - (bBuf[bOff + i] & 255);
      if (d !== 0) return d < 0 ? -1 : 1;
    }
    return 0;
  };

  const strlenRaw = (p) => {
    let off = p & W2_MASK;
    const start = off;
    const limit = u8.length;
    while (off < limit && u8[off] !== 0) off++;
    return off - start;
  };

  const sliceRaw = (p, len, byte) => {
    hasSlices = true;
    const off = p & W2_MASK;
    if (byte === -1) return { $b: i8, $o: off, $l: len };
    return { $b: u8, $o: off, $l: len };
  };

  let big32 = null;
  let big2_32 = null;

  const loadI64 = (addr, signed) => {
    if (big2_32 === null) {
      big32 = BigInt(32);
      big2_32 = BigInt(4294967296);
    }
    const off = addr & W2_MASK;
    let lo;
    let hi;
    if ((off & 3) === 0) {
      const w = off >>> 2;
      lo = u32[w];
      hi = signed ? i32[w + 1] : u32[w + 1];
    } else {
      lo = dv.getUint32(off, true);
      hi = signed ? dv.getInt32(off + 4, true) : dv.getUint32(off + 4, true);
    }
    return BigInt(hi) * big2_32 + BigInt(lo);
  };

  const hasDvBig = typeof DataView !== "undefined" && typeof DataView.prototype.setBigUint64 === "function";

  const storeI64 = hasDvBig
    ? (addr, val) => {
        dv.setBigUint64(addr & W2_MASK, val, true);
      }
    : (addr, val) => {
        if (big32 === null) {
          big32 = BigInt(32);
          big2_32 = BigInt(4294967296);
        }
        const off = addr & W2_MASK;
        const u = BigInt.asUintN(64, val);
        const lo = Number(BigInt.asUintN(32, u));
        const hi = Number(u >> big32);
        if ((off & 3) === 0) {
          const w = off >>> 2;
          u32[w] = lo;
          u32[w + 1] = hi;
        } else {
          dv.setUint32(off, lo, true);
          dv.setUint32(off + 4, hi, true);
        }
      };

  const w2 = {
    active: false,
    all_raw: false,
    bufSym: _w2_buf,
    u8: null,
    i8: null,
    i16: null,
    u16: null,
    i32: null,
    u32: null,
    f32: null,
    f64: null,
    dv: null,
    live: null,
    recover_addr: recoverAddr,
    live_bytes: getLiveBytes,
    alloc: (size, align) => allocRaw(size, align, false),
    alloc_zeroed: (size, align) => allocRaw(size, align, true),
    static_alloc: staticAlloc,
    realloc: reallocRaw,
    dealloc: deallocRaw,
    check_live: checkLive,
    copy: copyRaw,
    fill: fillRaw,
    cmp: cmpRaw,
    strlen: strlenRaw,
    slice: sliceRaw,
    load_byte: (addr, signed) => {
      const off = addr & W2_MASK;
      return signed ? i8[off] : u8[off];
    },
    store_byte: (addr, val) => {
      u8[addr & W2_MASK] = val & 255;
    },
    load_i16: (addr) => {
      const off = addr & W2_MASK;
      return (off & 1) === 0 ? i16[off >>> 1] : dv.getInt16(off, true);
    },
    load_u16: (addr) => {
      const off = addr & W2_MASK;
      return (off & 1) === 0 ? u16[off >>> 1] : dv.getUint16(off, true);
    },
    load_i32: (addr) => {
      const off = addr & W2_MASK;
      return (off & 3) === 0 ? i32[off >>> 2] : dv.getInt32(off, true);
    },
    load_u32: (addr) => {
      const off = addr & W2_MASK;
      return (off & 3) === 0 ? u32[off >>> 2] : dv.getUint32(off, true);
    },
    load_f32: (addr) => {
      const off = addr & W2_MASK;
      return (off & 3) === 0 ? f32[off >>> 2] : dv.getFloat32(off, true);
    },
    load_f64: (addr) => {
      const off = addr & W2_MASK;
      return (off & 7) === 0 ? f64[off >>> 3] : dv.getFloat64(off, true);
    },
    load_i64: (addr) => loadI64(addr, true),
    load_u64: (addr) => loadI64(addr, false),
    store_i16: (addr, val) => {
      const off = addr & W2_MASK;
      if ((off & 1) === 0) i16[off >>> 1] = val;
      else dv.setInt16(off, val, true);
    },
    store_i32: (addr, val) => {
      const off = addr & W2_MASK;
      if ((off & 3) === 0) i32[off >>> 2] = val;
      else dv.setInt32(off, val, true);
    },
    store_f32: (addr, val) => {
      const off = addr & W2_MASK;
      if ((off & 3) === 0) f32[off >>> 2] = val;
      else dv.setFloat32(off, val, true);
    },
    store_f64: (addr, val) => {
      const off = addr & W2_MASK;
      if ((off & 7) === 0) f64[off >>> 3] = val;
      else dv.setFloat64(off, val, true);
    },
    store_i64: storeI64,
    halloc: (v) => {
      const id = hfree.length > 0 ? hfree.pop() : handles.length;
      handles[id] = v;
      return id | 0;
    },
    hget: (id) => handles[id],
    hset: (id, v) => {
      handles[id] = v;
    },
    hdrop: (id) => {
      if (id > 0 && id < handles.length) {
        handles[id] = undefined;
        hfree.push(id);
      }
    },
    sp_push: (size, align) => {
      ensureInit();
      const a = align > 1 ? align : 1;
      const prev = sp;
      const next = (sp - size) & ~(a - 1);
      if (next < STACK_MIN) {
        throw globalThis.__rt.abort_error(
          new Error("mires: World-2 shadow stack overflow"),
        );
      }
      sp = next;
      setLive(next & ~7, (prev + 7) & ~7);
      return (W2_BASE + next) >>> 0;
    },
    sp_pop: (saved) => {
      const prev = sp;
      const next = saved & W2_MASK;
      if (liveBits !== null && next > prev) clearLive(prev & ~7, next & ~7);
      sp = next;
    },
    sp_mark: () => (W2_BASE + sp) >>> 0,
  };
  globalThis.__rt._w2 = w2;
  return w2;
})();

globalThis.__rt._w2_u8 = globalThis.__rt._w2_enable.u8;
globalThis.__rt._w2_i8 = globalThis.__rt._w2_enable.i8;
globalThis.__rt._w2_i16 = globalThis.__rt._w2_enable.i16;
globalThis.__rt._w2_u16 = globalThis.__rt._w2_enable.u16;
globalThis.__rt._w2_i32 = globalThis.__rt._w2_enable.i32;
globalThis.__rt._w2_u32 = globalThis.__rt._w2_enable.u32;
globalThis.__rt._w2_f32 = globalThis.__rt._w2_enable.f32;
globalThis.__rt._w2_f64 = globalThis.__rt._w2_enable.f64;
globalThis.__rt._w2_dv = globalThis.__rt._w2_enable.dv;
globalThis.__rt._w2_live = globalThis.__rt._w2_enable.live;
globalThis.__rt.w2_alloc = (size, align) => globalThis.__rt._w2_enable.alloc(size, align);
globalThis.__rt.w2_alloc_zeroed = (size, align) => globalThis.__rt._w2_enable.alloc_zeroed(size, align);
globalThis.__rt.w2_static = (bytes, align) => globalThis.__rt._w2_enable.static_alloc(bytes, align);
globalThis.__rt.w2_realloc = (p, oldSize, align, newSize) =>
  globalThis.__rt._w2_enable.realloc(p, oldSize, align, newSize);
globalThis.__rt.w2_dealloc = (p, size, align) => globalThis.__rt._w2_enable.dealloc(p, size, align);
globalThis.__rt.w2_check_live = (p) => globalThis.__rt._w2_enable.check_live(p);
globalThis.__rt.w2_load_i8 = (p) => globalThis.__rt._w2_enable.load_byte(p, true);
globalThis.__rt.w2_load_u8 = (p) => globalThis.__rt._w2_enable.load_byte(p, false);
globalThis.__rt.w2_load_i16 = (p) => globalThis.__rt._w2_enable.load_i16(p);
globalThis.__rt.w2_load_u16 = (p) => globalThis.__rt._w2_enable.load_u16(p);
globalThis.__rt.w2_load_i32 = (p) => globalThis.__rt._w2_enable.load_i32(p);
globalThis.__rt.w2_load_u32 = (p) => globalThis.__rt._w2_enable.load_u32(p);
globalThis.__rt.w2_load_f32 = (p) => globalThis.__rt._w2_enable.load_f32(p);
globalThis.__rt.w2_load_f64 = (p) => globalThis.__rt._w2_enable.load_f64(p);
globalThis.__rt.w2_load_i64 = (p) => globalThis.__rt._w2_enable.load_i64(p);
globalThis.__rt.w2_load_u64 = (p) => globalThis.__rt._w2_enable.load_u64(p);
globalThis.__rt.w2_store_i8 = (p, v) => globalThis.__rt._w2_enable.store_byte(p, v);
globalThis.__rt.w2_store_i16 = (p, v) => globalThis.__rt._w2_enable.store_i16(p, v);
globalThis.__rt.w2_store_i32 = (p, v) => globalThis.__rt._w2_enable.store_i32(p, v);
globalThis.__rt.w2_store_f32 = (p, v) => globalThis.__rt._w2_enable.store_f32(p, v);
globalThis.__rt.w2_store_f64 = (p, v) => globalThis.__rt._w2_enable.store_f64(p, v);
globalThis.__rt.w2_store_i64 = (p, v) => globalThis.__rt._w2_enable.store_i64(p, v);
globalThis.__rt.w2_halloc = (v) => globalThis.__rt._w2_enable.halloc(v);
globalThis.__rt.w2_hget = (id) => globalThis.__rt._w2_enable.hget(id);
globalThis.__rt.w2_hset = (id, v) => globalThis.__rt._w2_enable.hset(id, v);
globalThis.__rt.w2_hdrop = (id) => globalThis.__rt._w2_enable.hdrop(id);
globalThis.__rt.w2_slice = (p, len, byte) => globalThis.__rt._w2_enable.slice(p, len, byte);
globalThis.__rt.w2_sp_push = (size, align) => globalThis.__rt._w2_enable.sp_push(size, align);
globalThis.__rt.w2_sp_pop = (saved) => globalThis.__rt._w2_enable.sp_pop(saved);
globalThis.__rt.w2_sp_mark = () => globalThis.__rt._w2_enable.sp_mark();
globalThis.__rt.w2_set_all_raw = (flag) => {
  const w2 = globalThis.__rt._w2_enable;
  w2.all_raw = !!flag;
  if (flag && !w2.active) {
    const p = w2.alloc(8, 8);
    w2.dealloc(p, 8, 8);
  }
};
