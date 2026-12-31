// Std-support helpers. Append below, do not reorder.
globalThis.__rt._unwind_panic = true;
globalThis.__rt.js_eprint_str = (s) => console.error(s);
let _panic_errors_cache = null;
globalThis.__rt._panic_errors = () => {
  if (_panic_errors_cache === null) {
    const key = Symbol.for("mires.panic-errors.v1");
    _panic_errors_cache = globalThis[key] || (globalThis[key] = new WeakSet());
  }
  return _panic_errors_cache;
};
globalThis.__rt.is_panic = (error) => __rt._panic_errors().has(error);
let _unwind_state_cache = null;
globalThis.__rt._unwind_state = () => {
  if (_unwind_state_cache === null) {
    const key = Symbol.for("mires.unwind-state.v1");
    _unwind_state_cache = globalThis[key] || (globalThis[key] = { d: 0 });
  }
  return _unwind_state_cache;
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
globalThis.__rt._drop_fr = (() => {
  let cache;
  return () => {
    if (cache === undefined) {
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
      cache = reg;
    }
    return cache;
  };
})();
globalThis.__rt.cb_once = (fn, drop) => {
  let done = false;
  if (drop === undefined || drop === null) {
    return (...a) => {
      if (done) throw new Error("mires FnOnce callback was already invoked");
      done = true;
      return fn(...a);
    };
  }
  const reg = globalThis.__rt._drop_fr();
  const f = (...a) => {
    if (done) throw new Error("mires FnOnce callback was already invoked");
    done = true;
    if (reg !== null) reg.unregister(f);
    try {
      return fn(...a);
    } finally {
      drop();
    }
  };
  if (reg !== null) reg.register(f, drop, f);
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
  let pendingDrop = false;
  const hasDrop = drop !== undefined && drop !== null;
  const reg = hasDrop ? globalThis.__rt._drop_fr() : null;
  const finishDrop = () => {
    if (hasDrop) {
      if (reg !== null) reg.unregister(f);
      drop();
    }
  };
  const f = (...a) => {
    if (dead) throw new Error("mires callback was already disposed");
    if (busy) throw new Error("mires callback re-entrantly invoked");
    busy = true;
    try {
      return fn(...a);
    } finally {
      busy = false;
      if (pendingDrop) {
        pendingDrop = false;
        finishDrop();
      }
    }
  };
  f.dispose = () => {
    if (dead) return;
    dead = true;
    if (busy) {
      pendingDrop = true;
      return;
    }
    finishDrop();
  };
  if (reg !== null) reg.register(f, drop, f);
  return f;
};
globalThis.__rt.cb_fn = (fn, drop) => {
  if (drop !== undefined && drop !== null) {
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null) reg.register(fn, drop, fn);
  }
  return fn;
};
globalThis.__rt.cb_replace = (fn, prev) => {
  if (typeof prev === "function" && Object.prototype.hasOwnProperty.call(prev, "$f")) {
    prev.$f = fn;
    return prev;
  }
  const w = (...a) => w.$f(...a);
  w.$f = fn;
  return w;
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
  if (drop !== undefined && drop !== null) {
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null) reg.register(cell, { f: drop, p: val }, cell);
  }
  return cell;
};
globalThis.__rt.box_replace = (cell, val, drop) => {
  if (!cell || typeof cell.$b !== "number" || cell.$b !== 0) {
    return globalThis.__rt.box_new(val, drop);
  }
  const old_d = cell.$d;
  const old_v = cell.$v;
  const hasOld = old_d !== undefined && old_d !== null;
  const hasNew = drop !== undefined && drop !== null;
  const reg = hasOld || hasNew ? globalThis.__rt._drop_fr() : null;
  if (reg !== null && hasOld) reg.unregister(cell);
  cell.$v = val;
  cell.$d = drop;
  if (hasNew && reg !== null) {
    reg.register(cell, { f: drop, p: val }, cell);
  }
  if (hasOld) old_d(old_v);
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
  if (cell.$d !== undefined && cell.$d !== null) {
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null) reg.unregister(cell);
  }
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
  const d = cell.$d;
  const v = cell.$v;
  const hasD = d !== undefined && d !== null;
  if (hasD) {
    const reg = globalThis.__rt._drop_fr();
    if (reg !== null) reg.unregister(cell);
  }
  cell.$v = undefined;
  cell.$d = undefined;
  if (hasD) d(v);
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

// Virtual read-only fixture filesystem and test-env bridge (`globalThis.__mires_rofs`,
// `globalThis.__mires_test_env`). Append below, do not reorder.
//
// `js_rofs_op(op, path)` stages UTF-8/binary response bytes in a global symbol slot and
// returns the byte count (`>= 0`) or a negative error code (`-1` Unsupported, `-2` NotFound,
// `-3` PermissionDenied, `-4` NotADirectory, `-5` IsADirectory, `-6` InvalidInput,
// `-7` AlreadyExists, `-8` ReadOnlyFilesystem). Always returns `-1` when unmounted.
globalThis.__rt.js_rofs_op = (op, path) => {
  const key = Symbol.for("mires.rofs-pending.v1");
  globalThis[key] = null;
  if (typeof path !== "string") return -6;
  const hasOwn = Object.prototype.hasOwnProperty;
  const rofs = globalThis.__mires_rofs;
  const hasRofs = typeof rofs === "object" && rofs !== null;
  try {
    if (op === 6) {
      let env = globalThis.__mires_test_env;
      if ((typeof env !== "object" || env === null) && hasRofs && typeof rofs.env === "object" && rofs.env !== null) {
        env = rofs.env;
      }
      if (typeof env !== "object" || env === null || !hasOwn.call(env, path)) return -2;
      const val = env[path];
      if (typeof val !== "string") return -2;
      const bytes = globalThis.__rt._encoder.encode(val);
      if (bytes.length > 0x7fffffff) return -6;
      if (bytes.length > 0) globalThis[key] = bytes;
      return bytes.length;
    }
    if (!hasRofs) return -1;
    if (op === 5) {
      if (typeof rofs.root !== "string" || rofs.root.length === 0) return -1;
      const bytes = globalThis.__rt._encoder.encode(rofs.root);
      if (bytes.length > 0x7fffffff) return -6;
      if (bytes.length > 0) globalThis[key] = bytes;
      return bytes.length;
    }
    if (op === 0) {
      if (typeof rofs.readFile !== "function") return -1;
      const res = rofs.readFile(path);
      if (typeof res === "number") return res < 0 ? (res | 0) : -1;
      if (res === null || typeof res !== "object" || !ArrayBuffer.isView(res) || res.BYTES_PER_ELEMENT !== 1) {
        return -1;
      }
      const len = res.byteLength;
      if (len > 0x7fffffff) return -6;
      if (len > 0) globalThis[key] = res;
      return len;
    }
    if (op === 1 || op === 2) {
      const fn = op === 2 && typeof rofs.lstat === "function" ? rofs.lstat : rofs.stat;
      if (typeof fn !== "function") return -1;
      const st = fn.call(rofs, path);
      if (typeof st === "number") return st < 0 ? (st | 0) : -1;
      if (st === null || typeof st !== "object") return -1;
      const flags =
        (hasOwn.call(st, "isFile") && st.isFile === true ? 1 : 0) |
        (hasOwn.call(st, "isDir") && st.isDir === true ? 2 : 0) |
        (hasOwn.call(st, "isSymlink") && st.isSymlink === true ? 4 : 0);
      const rawLen = hasOwn.call(st, "len") && typeof st.len === "number" && st.len > 0 && Number.isFinite(st.len)
        ? Math.floor(st.len)
        : 0;
      const lo = rawLen >>> 0;
      const hi = Math.floor(rawLen / 4294967296) >>> 0;
      const out = new Uint8Array(12);
      out[0] = flags;
      out[4] = lo & 0xff;
      out[5] = (lo >>> 8) & 0xff;
      out[6] = (lo >>> 16) & 0xff;
      out[7] = (lo >>> 24) & 0xff;
      out[8] = hi & 0xff;
      out[9] = (hi >>> 8) & 0xff;
      out[10] = (hi >>> 16) & 0xff;
      out[11] = (hi >>> 24) & 0xff;
      globalThis[key] = out;
      return 12;
    }
    if (op === 3) {
      if (typeof rofs.readDir !== "function") return -1;
      const entries = rofs.readDir(path);
      if (typeof entries === "number") return entries < 0 ? (entries | 0) : -1;
      if (!Array.isArray(entries)) return -1;
      const encoded = [];
      let total = 0;
      for (let i = 0; i < entries.length; i++) {
        const e = entries[i];
        if (e === null || typeof e !== "object" || !hasOwn.call(e, "name") || typeof e.name !== "string") {
          return -1;
        }
        const nameBytes = globalThis.__rt._encoder.encode(e.name);
        const flags =
          (hasOwn.call(e, "isFile") && e.isFile === true ? 1 : 0) |
          (hasOwn.call(e, "isDir") && e.isDir === true ? 2 : 0) |
          (hasOwn.call(e, "isSymlink") && e.isSymlink === true ? 4 : 0);
        total += 5 + nameBytes.length;
        if (total > 0x7fffffff) return -6;
        encoded.push([flags, nameBytes]);
      }
      if (total === 0) return 0;
      const out = new Uint8Array(total);
      let pos = 0;
      for (let i = 0; i < encoded.length; i++) {
        const item = encoded[i];
        const nb = item[1];
        const nl = nb.length >>> 0;
        out[pos++] = item[0];
        out[pos++] = nl & 0xff;
        out[pos++] = (nl >>> 8) & 0xff;
        out[pos++] = (nl >>> 16) & 0xff;
        out[pos++] = (nl >>> 24) & 0xff;
        out.set(nb, pos);
        pos += nl;
      }
      globalThis[key] = out;
      return total;
    }
    if (op === 4) {
      if (typeof rofs.canonicalize !== "function") return -1;
      const canon = rofs.canonicalize(path);
      if (typeof canon === "number") return canon < 0 ? (canon | 0) : -1;
      if (typeof canon !== "string") return -1;
      const bytes = globalThis.__rt._encoder.encode(canon);
      if (bytes.length > 0x7fffffff) return -6;
      if (bytes.length > 0) globalThis[key] = bytes;
      return bytes.length;
    }
    return -6;
  } catch (_) {
    globalThis[key] = null;
    return -1;
  }
};
globalThis.__rt.js_rofs_take = (ptr, len) => {
  const key = Symbol.for("mires.rofs-pending.v1");
  const src = globalThis[key];
  globalThis[key] = null;
  if (len === 0) return 0;
  if (
    typeof len !== "number" ||
    len < 0 ||
    src === null ||
    typeof src !== "object" ||
    !ArrayBuffer.isView(src) ||
    src.BYTES_PER_ELEMENT !== 1 ||
    src.byteLength < len
  ) {
    return -6;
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
    if (ptr.$s !== undefined) return -6;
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
    return -6;
  }
  if (buf === null || typeof buf !== "object") return -6;
  if (typeof off === "string") {
    if (len !== 1) return -6;
  } else if (typeof off !== "number" || off < 0) {
    return -6;
  }
  const blk = globalThis.__rt._blk_get(buf);
  if (blk !== undefined && blk.es === 1 && blk.fresh) blk.fresh = false;
  try {
    const view =
      len === src.byteLength
        ? src
        : typeof src.subarray === "function"
          ? src.subarray(0, len)
          : new Uint8Array(src.buffer, src.byteOffset, len);
    if (ArrayBuffer.isView(buf) && buf.BYTES_PER_ELEMENT === 1) {
      buf.set(view, off);
    } else if (ArrayBuffer.isView(buf) && typeof buf.setUint8 === "function") {
      for (let i = 0; i < len; i++) buf.setUint8(off + i, view[i]);
    } else if (typeof off === "string") {
      globalThis.__rt._set_prop(buf, off, view[0]);
    } else {
      for (let i = 0; i < len; i++) buf[off + i] = view[i];
    }
  } catch (_) {
    return -6;
  }
  return 0;
};


