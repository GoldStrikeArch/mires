// Std-support helpers. Append below, do not reorder.
globalThis.__rt._unwind_panic = true;
globalThis.__rt.js_eprint_str = (s) => console.error(s);
globalThis.__rt._panic_errors = () => {
  const key = Symbol.for("mires.panic-errors.v1");
  return globalThis[key] || (globalThis[key] = new WeakSet());
};
globalThis.__rt.is_panic = (error) => __rt._panic_errors().has(error);
globalThis.__rt._unwind_state = () => {
  const key = Symbol.for("mires.unwind-state.v1");
  return globalThis[key] || (globalThis[key] = { d: 0 });
};
globalThis.__rt.unwind_enter = (error) => {
  if (__rt.is_panic(error)) __rt._unwind_state().d++;
};
globalThis.__rt.unwind_exit = (error) => {
  if (__rt.is_panic(error)) {
    const st = __rt._unwind_state();
    if (st.d > 0) st.d--;
  }
};
globalThis.__rt.js_unwind_depth = () => __rt._unwind_state().d;
globalThis.__rt.js_set_unwind_depth = (d) => {
  __rt._unwind_state().d = d;
};
globalThis.__rt.js_panic_error = (msg) => {
  const set = __rt._panic_errors();
  const error = new Error("rust panic: " + msg);
  set.add(error);
  throw error;
};
globalThis.__rt.js_now_ms = () => (typeof performance !== "undefined" && typeof performance.now === "function" ? performance.now() : Date.now());
globalThis.__rt.js_epoch_ms = () => Date.now();
globalThis.__rt.js_catch_unwind = (fn, arg) => {
  const st = __rt._unwind_state();
  const saved = st.d;
  try {
    return { ok: true, value: fn(arg) };
  } catch (e) {
    st.d = saved;
    if (__rt.is_abort(e)) throw e;
    return { ok: false, error: e };
  }
};

// Wave 2: Unified closure bridge, HostBox direct GC handles, and class FinalizationRegistry.
// Append below, do not reorder.
globalThis.__rt._drop_fr = () => {
  const key = Symbol.for("mires.drop-fr.v1");
  let reg = globalThis[key];
  if (reg === undefined) {
    reg = typeof FinalizationRegistry === "function"
      ? new FinalizationRegistry((held) => {
          if (typeof held === "function") held();
          else if (held && typeof held.f === "function") held.f(held.p);
        })
      : null;
    globalThis[key] = reg;
  }
  return reg;
};
globalThis.__rt.cb_once = (fn, drop) => {
  let done = false;
  const f = (...a) => {
    if (done) throw new Error("mires FnOnce callback was already invoked");
    done = true;
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null && drop !== undefined) reg.unregister(f);
    try {
      return fn(...a);
    } finally {
      if (drop !== undefined) drop();
    }
  };
  if (drop !== undefined) {
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null) reg.register(f, drop, f);
  }
  return f;
};
globalThis.__rt.cb_mut = (fn) => {
  let busy = false;
  return (...a) => {
    if (busy) throw new Error("mires FnMut callback re-entrantly invoked");
    busy = true;
    try {
      return fn(...a);
    } finally {
      busy = false;
    }
  };
};
globalThis.__rt.cb_disposable = (fn, drop) => {
  let dead = false;
  let busy = false;
  const f = (...a) => {
    if (dead) throw new Error("mires callback was already disposed");
    if (busy) throw new Error("mires callback re-entrantly invoked");
    busy = true;
    try {
      return fn(...a);
    } finally {
      busy = false;
    }
  };
  f.dispose = () => {
    if (dead) return;
    if (busy) throw new Error("mires callback cannot be disposed while running");
    dead = true;
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null && drop !== undefined) reg.unregister(f);
    if (drop !== undefined) drop();
  };
  if (drop !== undefined) {
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null) reg.register(f, drop, f);
  }
  return f;
};
globalThis.__rt.cb_scoped = (fn, scope) => {
  let dead = false;
  const wrapped = (...a) => {
    if (dead) throw new Error("mires scoped callback invoked after scope ended");
    return fn(...a);
  };
  try {
    return scope(wrapped);
  } finally {
    dead = true;
  }
};
globalThis.__rt.cb_scoped_mut = (fn, scope) => {
  let dead = false;
  let busy = false;
  const wrapped = (...a) => {
    if (dead) throw new Error("mires scoped callback invoked after scope ended");
    if (busy) throw new Error("mires scoped FnMut callback re-entrantly invoked");
    busy = true;
    try {
      return fn(...a);
    } finally {
      busy = false;
    }
  };
  try {
    return scope(wrapped);
  } finally {
    dead = true;
  }
};
globalThis.__rt.cb_scoped_once = (fn, scope) => {
  let dead = false;
  let done = false;
  const wrapped = (...a) => {
    if (dead) throw new Error("mires scoped callback invoked after scope ended");
    if (done) throw new Error("mires scoped FnOnce callback was already invoked");
    done = true;
    return fn(...a);
  };
  try {
    return scope(wrapped);
  } finally {
    dead = true;
  }
};
globalThis.__rt.box_new = (val, drop) => {
  const cell = { $v: val, $b: 0, $d: drop };
  if (drop !== undefined) {
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null) reg.register(cell, { f: drop, p: val }, cell);
  }
  return cell;
};
globalThis.__rt.box_replace = (cell, val, drop) => {
  if (!cell || typeof cell.$b !== "number" || cell.$b !== 0) {
    return globalThis.__rt.box_new(val, drop);
  }
  const reg = globalThis.__rt._drop_fr();
  const old_d = cell.$d;
  const old_v = cell.$v;
  if (reg !== null && old_d !== undefined) reg.unregister(cell);
  cell.$v = val;
  cell.$d = drop;
  if (drop !== undefined && reg !== null) {
    reg.register(cell, { f: drop, p: val }, cell);
  }
  if (old_d !== undefined) old_d(old_v);
  return cell;
};
globalThis.__rt.box_ref = (cell, fn) => {
  if (!cell || typeof cell.$b !== "number") throw new TypeError("invalid mires HostBox handle");
  if (cell.$b === -2) throw new Error("mires HostBox value was already taken or dropped");
  if (cell.$b < 0) throw new Error("mires HostBox is already mutably borrowed");
  cell.$b += 1;
  try {
    return fn(cell);
  } finally {
    cell.$b -= 1;
  }
};
globalThis.__rt.box_mut = (cell, fn) => {
  if (!cell || typeof cell.$b !== "number") throw new TypeError("invalid mires HostBox handle");
  if (cell.$b === -2) throw new Error("mires HostBox value was already taken or dropped");
  if (cell.$b !== 0) throw new Error("mires HostBox is already borrowed");
  cell.$b = -1;
  try {
    return fn(cell);
  } finally {
    cell.$b = 0;
  }
};
globalThis.__rt.box_take = (cell) => {
  if (!cell || typeof cell.$b !== "number") throw new TypeError("invalid mires HostBox handle");
  if (cell.$b === -2) return { ok: false, value: undefined };
  if (cell.$b !== 0) throw new Error("mires HostBox cannot be taken while borrowed");
  cell.$b = -2;
  const reg = globalThis.__rt._drop_fr();
  if (reg !== null && cell.$d !== undefined) reg.unregister(cell);
  const v = cell.$v;
  cell.$v = undefined;
  cell.$d = undefined;
  return { ok: true, value: v };
};
globalThis.__rt.box_drop = (cell) => {
  if (!cell || typeof cell.$b !== "number") throw new TypeError("invalid mires HostBox handle");
  if (cell.$b === -2) return;
  if (cell.$b !== 0) throw new Error("mires HostBox cannot be dropped while borrowed");
  cell.$b = -2;
  const reg = globalThis.__rt._drop_fr();
  const d = cell.$d;
  const v = cell.$v;
  if (reg !== null && d !== undefined) reg.unregister(cell);
  cell.$v = undefined;
  cell.$d = undefined;
  if (d !== undefined) d(v);
};
globalThis.__rt.box_alive = (cell) => !!cell && typeof cell.$b === "number" && cell.$b !== -2;

// Wave 7A: CSPRNG primitive backed by WebCrypto (`globalThis.crypto.getRandomValues`).
// Append below, do not reorder.
//
// Fills `len` bytes starting at `ptr` (a Mires `{ $b, $o }` pointer slot, a
// synthetic numeric address, or a bare JS array / ArrayBufferView) in chunks of
// at most 65,536 bytes to stay within WebCrypto's `QuotaExceededError` limit.
// Returns `0` on success, or `0x00020001` (`getrandom::Error::CUSTOM_START + 1`,
// valid for both `NonZeroI32` and `NonZeroU32`) when WebCrypto is unavailable or
// fails.
globalThis.__rt.js_getrandom_bytes = (ptr, len) => {
  if (len === 0) return 0;
  if (typeof len !== "number" || len < 0) return 131073;
  const c = globalThis.crypto;
  if (typeof c !== "object" || c === null || typeof c.getRandomValues !== "function") {
    return 131073;
  }
  if (typeof ptr === "number" && globalThis.__rt._live_addrs !== null && ptr >= 4096) {
    ptr = globalThis.__rt.resolve_addr(ptr, 1);
  }
  let buf;
  let off = 0;
  if (ptr !== null && typeof ptr === "object" && ptr.$b !== undefined) {
    if (globalThis.__rt._bv !== null) {
      if (
        ptr.$s !== undefined ||
        ptr.$es !== undefined ||
        (typeof ptr.$b === "object" && ptr.$b !== null && ptr.$b[globalThis.__rt._view_sym] !== undefined)
      ) {
        ptr = globalThis.__rt._bv.slice(ptr, len, 1);
      }
    }
    if (ptr.$s !== undefined) return 131073;
    buf = ptr.$b;
    off = ptr.$o;
    if (globalThis.__rt._element_view_of !== null && typeof buf === "object" && buf !== null) {
      const ev = globalThis.__rt._element_view_of.get(buf);
      if (ev !== undefined) {
        buf = ev.buf;
        off += ev.off;
      }
    }
  } else if (Array.isArray(ptr) || ArrayBuffer.isView(ptr)) {
    buf = ptr;
  } else {
    return 131073;
  }
  if (buf === null || typeof buf !== "object") return 131073;
  if (typeof off === "string") {
    if (len !== 1) return 131073;
  } else if (typeof off !== "number" || off < 0) {
    return 131073;
  }
  const blk = globalThis.__rt._blk_get(buf);
  if (blk !== undefined && blk.es === 1 && blk.fresh) blk.fresh = false;
  try {
    const chunkSize = len < 65536 ? len : 65536;
    const tmp = new Uint8Array(chunkSize);
    const isByteView = ArrayBuffer.isView(buf) && buf.BYTES_PER_ELEMENT === 1;
    const isDataView = ArrayBuffer.isView(buf) && typeof buf.setUint8 === "function";
    for (let pos = 0; pos < len; pos += 65536) {
      const n = len - pos < 65536 ? len - pos : 65536;
      const view = n === tmp.length ? tmp : tmp.subarray(0, n);
      c.getRandomValues(view);
      if (isByteView) {
        buf.set(view, off + pos);
      } else if (isDataView) {
        for (let i = 0; i < n; i++) buf.setUint8(off + pos + i, view[i]);
      } else if (typeof off === "string") {
        globalThis.__rt._set_prop(buf, off, view[0]);
      } else {
        for (let i = 0; i < n; i++) buf[off + pos + i] = view[i];
      }
    }
  } catch (_) {
    return 131073;
  }
  return 0;
};

// Fast closure-free HostBox value read (`mires.host.boxval`) and zero-copy NativeVec -> JS Array
// (`mires.host.vecarr`). Append below, do not reorder.
globalThis.__rt.box_val = (cell) => {
  if (!cell || typeof cell.$b !== "number") throw new TypeError("invalid mires HostBox handle");
  if (cell.$b === -2) throw new Error("mires HostBox value was already taken or dropped");
  if (cell.$b < 0) throw new Error("mires HostBox is already mutably borrowed");
  return cell.$v;
};
globalThis.__rt.box_val_nstr = (cell) => {
  if (!cell || typeof cell.$b !== "number") throw new TypeError("invalid mires HostBox handle");
  if (cell.$b === -2) throw new Error("mires HostBox value was already taken or dropped");
  if (cell.$b < 0) throw new Error("mires HostBox is already mutably borrowed");
  const s = cell.$v.s;
  return { s: s, cap: s.length };
};
globalThis.__rt.nv_to_arr = (v) => {
  const n = v.len;
  if (n === 0) return [];
  const b = v.buf;
  if (b.length !== n) b.length = n;
  return b;
};

// Bit-exact IEEE-754 `fmaf32(a, b, c)` via exact f64 product, Knuth TwoSum,
// and Boldo-Melquiond round-to-odd before Math.fround.
globalThis.__rt.fmaf32 = (a, b, c) => {
  const xy = a * b;
  const s = xy + c;
  if (!Number.isFinite(s) || s === 0) return Math.fround(s);
  const av = s - c;
  const bv = s - av;
  const e = (xy - av) + (c - bv);
  if (e === 0) return Math.fround(s);
  const dv = globalThis.__rt._num_dv;
  dv.setFloat64(0, s, false);
  const lo = dv.getUint32(4, false);
  if ((lo & 1) === 0) {
    if ((s > 0) === (e > 0)) {
      dv.setUint32(4, (lo + 1) >>> 0, false);
    } else if (lo === 0) {
      dv.setUint32(0, (dv.getUint32(0, false) - 1) >>> 0, false);
      dv.setUint32(4, 0xffffffff, false);
    } else {
      dv.setUint32(4, (lo - 1) >>> 0, false);
    }
    return Math.fround(dv.getFloat64(0, false));
  }
  return Math.fround(s);
};

// Bit-exact IEEE-754 `fmaf64(a, b, c)` via exponent normalization, Dekker-Veltkamp
// exact product, Boldo-Melquiond round-to-odd summation, and single-rounded subnormal rescaling.
globalThis.__rt.fmaf64 = (a, b, c) => {
  if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) {
    if (Number.isFinite(a) && Number.isFinite(b) && (c === Infinity || c === -Infinity)) return c;
    return a * b + c;
  }
  if (a === 0 || b === 0) return a * b + c;
  if (c === 0) return a * b;
  const dv = globalThis.__rt._num_dv;
  const norm = (x) => {
    dv.setFloat64(0, x, false);
    let hi = dv.getUint32(0, false);
    let e = (hi >>> 20) & 0x7ff;
    if (e === 0) {
      dv.setFloat64(0, x * 18014398509481984, false);
      hi = dv.getUint32(0, false);
      e = ((hi >>> 20) & 0x7ff) - 54;
    }
    dv.setUint32(0, ((hi & 0x800fffff) | 0x3ff00000) >>> 0, false);
    return [dv.getFloat64(0, false), e - 1023];
  };
  const pow2 = (e) => {
    dv.setUint32(0, ((e + 1023) << 20) >>> 0, false);
    dv.setUint32(4, 0, false);
    return dv.getFloat64(0, false);
  };
  const rto = (x, er) => {
    if (er === 0) return x;
    dv.setFloat64(0, x, false);
    const rl = dv.getUint32(4, false);
    if ((rl & 1) !== 0) return x;
    if ((x > 0) === (er > 0)) {
      dv.setUint32(4, (rl + 1) >>> 0, false);
    } else if (rl === 0) {
      dv.setUint32(0, (dv.getUint32(0, false) - 1) >>> 0, false);
      dv.setUint32(4, 0xffffffff, false);
    } else {
      dv.setUint32(4, (rl - 1) >>> 0, false);
    }
    return dv.getFloat64(0, false);
  };
  const na = norm(a), nb = norm(b), nc = norm(c);
  const as = na[0], bs = nb[0], cn = nc[0];
  const eab = na[1] + nb[1];
  const d = nc[1] - eab;
  if (d >= 58) return c;
  const cs = d <= -110 ? (cn > 0 ? pow2(-110) : -pow2(-110)) : cn * pow2(d);
  const p = as * bs;
  const ca = 134217729 * as, ah = ca - (ca - as), al = as - ah;
  const cb = 134217729 * bs, bh = cb - (cb - bs), bl = bs - bh;
  const pe = (((ah * bh - p) + ah * bl) + al * bh) + al * bl;
  const a1 = p + cs, ab = a1 - p, a2 = (p - (a1 - ab)) + (cs - ab);
  const b1 = pe + a2, bb = b1 - pe, b2 = (pe - (b1 - bb)) + (a2 - bb);
  const br = rto(b1, b2);
  const hi = a1 + br, hb = hi - a1, lo = (a1 - (hi - hb)) + (br - hb);
  if (hi === 0) return 0;
  dv.setFloat64(0, hi, false);
  const hiu = dv.getUint32(0, false);
  const eres = (((hiu >>> 20) & 0x7ff) - 1023) + eab;
  if (eres > 1023) return hi > 0 ? Infinity : -Infinity;
  if (eres >= -1022) {
    const s1 = eab >> 1;
    return (hi * pow2(s1)) * pow2(eab - s1);
  }
  if (eres < -1075) return hi < 0 ? -0 : 0;
  if (eres === -1023) {
    const hl = dv.getUint32(4, false);
    let res = hi;
    if ((hl & 1) !== 0) {
      if (lo !== 0 ? (hi > 0) === (lo > 0) : (hl & 2) !== 0) {
        if (hl === 0xffffffff) {
          dv.setUint32(0, (hiu + 1) >>> 0, false);
          dv.setUint32(4, 0, false);
        } else {
          dv.setUint32(4, (hl + 1) >>> 0, false);
        }
      } else {
        dv.setUint32(4, (hl - 1) >>> 0, false);
      }
      res = dv.getFloat64(0, false);
    }
    return (res * pow2(eab + 1022)) * 2.2250738585072014e-308;
  }
  return (rto(hi, lo) * pow2(eab + 1022)) * 2.2250738585072014e-308;
};

