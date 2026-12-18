// World-2 Fixed-Length Linear ArrayBuffer Heap (`[0x80000000, 0xFFFFFFFF]`).
//
// Strictly uses fixed-length `new ArrayBuffer(cap)` (NEVER ES2024 Resizable
// ArrayBuffer) so V8 TurboFan and JSC FTL stay on fixed-length TypedArray fast
// paths and World-1/World-2 `(Uint8Array, off, len)` slice boundaries stay 100%
// monomorphic with zero overhead.
//
// Installed lazily into `globalThis.__rt._w2` ONLY when `_w2_enable` (or any
// `w2_*` helper) is reachable; completely tree-shaken out of pure World-1 bundles.
globalThis.__rt._w2_enable = (() => {
  const W2_BASE = 2147483648; // 0x80000000
  const W2_MASK = 2147483647; // 0x7FFFFFFF
  const W2_MAX_BYTES = 1073741824; // 1 GiB linear cap (fits safely below 2 GiB)
  const STACK_TOP = 65536; // 64 KiB shadow stack at [64, 65536)
  const STACK_MIN = 64;
  const HDR_MAGIC = 0x57320000 | 0; // "W2" tag in high 16 bits; low 16 bits hold backPad (0 or 8)
  const HDR_MASK = -65536; // 0xFFFF0000 | 0
  const CLASS_SIZES = new Int32Array([
    16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096,
  ]);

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

  let top = STACK_TOP;
  let dirtyTop = STACK_TOP;
  let sp = STACK_TOP;
  let hasSlices = false;
  // 15 segregated O(1) bins (16..4096B) + bin 15 (>4096B); intrusive `next`/`size` in `i32`.
  const bins = new Int32Array(16);
  const handles = [undefined];
  const hfree = [];

  const bindBuffer = (nextAb) => {
    ab = nextAb;
    u8 = new Uint8Array(nextAb);
    i8 = new Int8Array(nextAb);
    i16 = new Int16Array(nextAb);
    u16 = new Uint16Array(nextAb);
    i32 = new Int32Array(nextAb);
    u32 = new Uint32Array(nextAb);
    f32 = new Float32Array(nextAb);
    f64 = new Float64Array(nextAb);
    dv = new DataView(nextAb);
    w2.u8 = u8;
    w2.i8 = i8;
    w2.i16 = i16;
    w2.u16 = u16;
    w2.i32 = i32;
    w2.u32 = u32;
    w2.f32 = f32;
    w2.f64 = f64;
    w2.dv = dv;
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

  const allocClass = (total) => {
    if (total <= 64) {
      if (total <= 24) return total <= 16 ? 0 : 1;
      if (total <= 32) return 2;
      return total <= 48 ? 3 : 4;
    }
    if (total <= 512) {
      if (total <= 128) return total <= 96 ? 5 : 6;
      if (total <= 256) return total <= 192 ? 7 : 8;
      return total <= 384 ? 9 : 10;
    }
    if (total <= 1024) return total <= 768 ? 11 : 12;
    if (total <= 4096) return total <= 2048 ? 13 : 14;
    return 15;
  };

  const freeClass = (total) => {
    if (total > 4096) return 15;
    if (total < 64) {
      if (total < 32) return total < 24 ? 0 : 1;
      return total < 48 ? 2 : 3;
    }
    if (total < 512) {
      if (total < 128) return total < 96 ? 4 : 5;
      if (total < 256) return total < 192 ? 6 : 7;
      return total < 384 ? 8 : 9;
    }
    if (total < 1024) return total < 768 ? 10 : 11;
    if (total < 2048) return 12;
    return total < 4096 ? 13 : 14;
  };

  const pushFree = (blk, size) => {
    while (size >= 16) {
      if (blk + size === top) {
        top = blk;
        return;
      }
      const cls = freeClass(size);
      if (cls < 15) {
        const clsSz = CLASS_SIZES[cls];
        const rem = size - clsSz;
        if (rem >= 16) {
          i32[blk >>> 2] = bins[cls];
          i32[(blk + 4) >>> 2] = clsSz;
          bins[cls] = blk;
          blk += clsSz;
          size = rem;
          continue;
        }
      }
      i32[blk >>> 2] = bins[cls];
      i32[(blk + 4) >>> 2] = size;
      bins[cls] = blk;
      return;
    }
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
    const pay = (sz + 7) & ~7;
    const minTotal = pay + 8;

    // Fast path: align <= 8 and small/medium size class (O(1) segregated LIFO bin pop).
    if (a === 8) {
      const cls = allocClass(minTotal);
      if (cls < 15) {
        const blk = bins[cls];
        if (blk !== 0) {
          bins[cls] = i32[blk >>> 2];
          const blkSz = i32[(blk + 4) >>> 2];
          i32[blk >>> 2] = blkSz | 1;
          i32[(blk + 4) >>> 2] = HDR_MAGIC;
          const aligned = blk + 8;
          if (zeroed) u8.fill(0, aligned, aligned + pay);
          return (W2_BASE + aligned) >>> 0;
        }
        const clsSz = CLASS_SIZES[cls];
        const blkOff = top;
        const end = blkOff + clsSz;
        grow(end);
        top = end;
        const aligned = blkOff + 8;
        if (zeroed && aligned < dirtyTop) {
          u8.fill(0, aligned, end < dirtyTop ? end : dirtyTop);
        }
        if (end > dirtyTop) dirtyTop = end;
        i32[blkOff >>> 2] = clsSz | 1;
        i32[(blkOff + 4) >>> 2] = HDR_MAGIC;
        return (W2_BASE + aligned) >>> 0;
      }
    }

    // Large or over-aligned allocation: search bin 15 first for first-fit with alignment.
    const mask = a - 1;
    let prev = 0;
    let cur = bins[15];
    while (cur !== 0) {
      const next = i32[cur >>> 2];
      const curSz = i32[(cur + 4) >>> 2];
      const curEnd = cur + curSz;
      const aligned = (cur + 8 + mask) & ~mask;
      if (aligned >= cur + 8 && aligned + pay <= curEnd) {
        if (prev === 0) bins[15] = next;
        else i32[prev >>> 2] = next;
        let lead = (aligned - 8) - cur;
        let blk = cur;
        let backPad = 0;
        if (lead >= 16) {
          pushFree(cur, lead);
          blk = aligned - 8;
        } else if (lead === 8) {
          backPad = 8;
        }
        const usedEnd = aligned + pay;
        const trail = curEnd - usedEnd;
        let total = usedEnd - blk;
        if (trail >= 16) {
          pushFree(usedEnd, trail);
        } else if (trail > 0) {
          total += trail;
        }
        i32[(aligned - 8) >>> 2] = total | 1;
        i32[(aligned - 4) >>> 2] = HDR_MAGIC | backPad;
        if (zeroed) u8.fill(0, aligned, aligned + pay);
        return (W2_BASE + aligned) >>> 0;
      }
      prev = cur;
      cur = next;
    }

    // Bump allocation from `top`.
    const aligned = (top + 8 + mask) & ~mask;
    const lead = (aligned - 8) - top;
    const cls = a === 8 ? 15 : allocClass(minTotal);
    const totalPay = a === 8 && cls < 15 ? CLASS_SIZES[cls] - 8 : pay;
    const end = aligned + totalPay;
    grow(end);
    let blk = top;
    let backPad = 0;
    if (lead >= 16) {
      pushFree(top, lead);
      blk = aligned - 8;
    } else if (lead === 8) {
      backPad = 8;
    }
    top = end;
    if (zeroed && aligned < dirtyTop) {
      u8.fill(0, aligned, end < dirtyTop ? end : dirtyTop);
    }
    if (end > dirtyTop) dirtyTop = end;
    const total = end - blk;
    i32[(aligned - 8) >>> 2] = total | 1;
    i32[(aligned - 4) >>> 2] = HDR_MAGIC | backPad;
    return (W2_BASE + aligned) >>> 0;
  };

  const deallocRaw = (addr, _size, _align) => {
    const off = addr & W2_MASK;
    if (ab === null || off < STACK_TOP + 8 || off >= top || (off & 7) !== 0) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 dealloc of a pointer that does not name a live allocation"),
      );
    }
    const hdrIdx = (off - 8) >>> 2;
    const hdr0 = i32[hdrIdx];
    const hdr1 = i32[hdrIdx + 1];
    if ((hdr0 & 1) === 0 || (hdr1 & HDR_MASK) !== HDR_MAGIC) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 dealloc of a pointer that does not name a live allocation"),
      );
    }
    const total = hdr0 & ~1;
    const backPad = hdr1 & 0xffff;
    const blk = off - 8 - backPad;
    i32[hdrIdx] = 0;
    i32[hdrIdx + 1] = 0;
    pushFree(blk, total);
  };

  const reallocRaw = (addr, oldSize, align, newSize) => {
    const off = addr & W2_MASK;
    if (ab === null || off < STACK_TOP + 8 || off >= top || (off & 7) !== 0) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 realloc of a pointer that does not name a live allocation"),
      );
    }
    const hdrIdx = (off - 8) >>> 2;
    const hdr0 = i32[hdrIdx];
    const hdr1 = i32[hdrIdx + 1];
    if ((hdr0 & 1) === 0 || (hdr1 & HDR_MASK) !== HDR_MAGIC) {
      throw globalThis.__rt.abort_error(
        new Error("mires: World-2 realloc of a pointer that does not name a live allocation"),
      );
    }
    const total = hdr0 & ~1;
    const backPad = hdr1 & 0xffff;
    const blk = off - 8 - backPad;
    const avail = total - 8 - backPad;
    const req = newSize > 0 ? newSize : 1;
    const reqPay = (req + 7) & ~7;
    if (reqPay <= avail) {
      if (blk + total === top && avail - reqPay >= 64) {
        const newTotal = backPad + 8 + reqPay;
        top = blk + newTotal;
        i32[hdrIdx] = newTotal | 1;
      }
      return addr >>> 0;
    }
    if (blk + total === top) {
      const newTotal = backPad + 8 + reqPay;
      const nextEnd = blk + newTotal;
      grow(nextEnd);
      top = nextEnd;
      if (nextEnd > dirtyTop) dirtyTop = nextEnd;
      i32[hdrIdx] = newTotal | 1;
      return addr >>> 0;
    }
    const nextAddr = allocRaw(req, align, false);
    const nextOff = nextAddr & W2_MASK;
    const copyLen = oldSize < req ? oldSize : req;
    const bounded = copyLen < avail ? copyLen : avail;
    if (bounded > 0) u8.copyWithin(nextOff, off, off + bounded);
    i32[hdrIdx] = 0;
    i32[hdrIdx + 1] = 0;
    pushFree(blk, total);
    return nextAddr;
  };

  const copyRaw = (dst, src, count, _clone, _plain) => {
    if (count === 0) return;
    const dW2 = typeof dst === "number" && (dst | 0) < 0;
    const sW2 = typeof src === "number" && (src | 0) < 0;
    if (dW2 && sW2) {
      const doff = dst & W2_MASK;
      const soff = src & W2_MASK;
      if (doff !== soff) u8.copyWithin(doff, soff, soff + count);
      return;
    }
    if (dW2 && src !== null && typeof src === "object" && src.$b !== undefined) {
      const doff = dst & W2_MASK;
      const sb = src.$b;
      const soff = src.$o;
      if (sb instanceof Uint8Array && src.$s === undefined) {
        u8.set(sb.subarray(soff, soff + count), doff);
        return;
      }
      for (let i = 0; i < count; i++) {
        u8[doff + i] = sb[soff + i] & 255;
      }
      return;
    }
    if (sW2 && dst !== null && typeof dst === "object" && dst.$b !== undefined) {
      const soff = src & W2_MASK;
      const db = dst.$b;
      const doff = dst.$o;
      if (db instanceof Uint8Array && dst.$s === undefined) {
        db.set(u8.subarray(soff, soff + count), doff);
        return;
      }
      for (let i = 0; i < count; i++) {
        db[doff + i] = u8[soff + i];
      }
      return;
    }
    throw globalThis.__rt.abort_error(
      new Error("mires: World-2 copy received an unsupported pointer form"),
    );
  };

  const fillRaw = (dst, byte, count) => {
    if (count === 0) return;
    const off = dst & W2_MASK;
    u8.fill(byte & 255, off, off + count);
  };

  const cmpRaw = (a, b, count) => {
    if (count === 0) return 0;
    const aW2 = typeof a === "number" && (a | 0) < 0;
    const bW2 = typeof b === "number" && (b | 0) < 0;
    const aOff = aW2 ? (a & W2_MASK) : a.$o;
    const bOff = bW2 ? (b & W2_MASK) : b.$o;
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

  const loadI64 = (addr, signed) => {
    const off = addr & W2_MASK;
    const lo = (off & 3) === 0 ? u32[off >>> 2] : dv.getUint32(off, true);
    const hi = (off & 3) === 0
      ? (signed ? i32[(off >>> 2) + 1] : u32[(off >>> 2) + 1])
      : (signed ? dv.getInt32(off + 4, true) : dv.getUint32(off + 4, true));
    return BigInt(hi) * BigInt(4294967296) + BigInt(lo);
  };

  const storeI64 = (addr, val) => {
    const off = addr & W2_MASK;
    const u = BigInt.asUintN(64, val);
    const lo = Number(BigInt.asUintN(32, u));
    const hi = Number(BigInt.asUintN(32, u >> BigInt(32)));
    if ((off & 3) === 0) {
      u32[off >>> 2] = lo;
      u32[(off >>> 2) + 1] = hi;
    } else {
      dv.setUint32(off, lo, true);
      dv.setUint32(off + 4, hi, true);
    }
  };

  const w2 = {
    active: false,
    all_raw: false,
    u8: null,
    i8: null,
    i16: null,
    u16: null,
    i32: null,
    u32: null,
    f32: null,
    f64: null,
    dv: null,
    alloc: (size, align) => allocRaw(size, align, false),
    alloc_zeroed: (size, align) => allocRaw(size, align, true),
    realloc: reallocRaw,
    dealloc: deallocRaw,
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
      const next = (sp - size) & ~(a - 1);
      if (next < STACK_MIN) {
        throw globalThis.__rt.abort_error(
          new Error("mires: World-2 shadow stack overflow"),
        );
      }
      sp = next;
      return (W2_BASE + next) >>> 0;
    },
    sp_pop: (saved) => {
      sp = saved & W2_MASK;
    },
    sp_mark: () => (W2_BASE + sp) >>> 0,
  };
  globalThis.__rt._w2 = w2;
  return w2;
})();

globalThis.__rt.w2_alloc = (size, align) => globalThis.__rt._w2_enable.alloc(size, align);
globalThis.__rt.w2_alloc_zeroed = (size, align) => globalThis.__rt._w2_enable.alloc_zeroed(size, align);
globalThis.__rt.w2_realloc = (p, oldSize, align, newSize) =>
  globalThis.__rt._w2_enable.realloc(p, oldSize, align, newSize);
globalThis.__rt.w2_dealloc = (p, size, align) => globalThis.__rt._w2_enable.dealloc(p, size, align);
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
