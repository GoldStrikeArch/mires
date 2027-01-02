globalThis.__rt._cap_overflow = () => {
  if (globalThis.__rt._unwind_panic !== null) {
    globalThis.__rt.js_panic_error("capacity overflow");
  }
  globalThis.__rt.js_abort("capacity overflow");
};

globalThis.__rt.nstr_with_cap = (cap) => {
  if (cap > 2147483647) globalThis.__rt._cap_overflow();
  return { s: "", cap: cap };
};

globalThis.__rt._nstr_grow_cap = (s, req) => {
  let cap = s.cap * 2;
  if (req > cap) cap = req;
  if (cap < 8) cap = 8;
  s.cap = cap > 2147483647 ? 2147483647 : cap;
};

globalThis.__rt.nstr_grow = (s) => {
  const req = s.s.length;
  if (req > s.cap) globalThis.__rt._nstr_grow_cap(s, req);
};

globalThis.__rt.nstr_push = (s, rhs) => {
  s.s += rhs;
  const req = s.s.length;
  if (req > s.cap) globalThis.__rt._nstr_grow_cap(s, req);
};

globalThis.__rt.nstr_reserve = (s, add) => {
  const req = s.s.length + add;
  if (req > 2147483647) globalThis.__rt._cap_overflow();
  if (req > s.cap) globalThis.__rt._nstr_grow_cap(s, req);
};

globalThis.__rt.nstr_into_vec = (s) => {
  const str = s.s;
  const len = str.length;
  const cap = s.cap > len ? s.cap : len;
  if (cap === 0) {
    return {
      buf: { inner: { ptr: 1, cap: 0, alloc: undefined }, _marker: undefined },
      len: 0,
    };
  }
  const buf = new Uint8Array(cap);
  for (let i = 0; i < len; i++) buf[i] = str.charCodeAt(i);
  if (globalThis.__rt._blocks !== null) {
    globalThis.__rt._blocks.set(buf, {
      bytes: cap,
      es: 1,
      fresh: false,
      zeroed: false,
      sk: "u8",
      ind1: false,
      nb1: 0,
      cl: undefined,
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
      align: 16,
    });
  }
  return {
    buf: {
      inner: { ptr: { $b: buf, $o: 0 }, cap: cap, alloc: undefined },
      _marker: undefined,
    },
    len: len,
  };
};

globalThis.__rt.nstr_ascii_lower = (s) => {
  const n = s.length;
  let i = 0;
  let or = 0;
  for (; i < n; i++) {
    const c = s.charCodeAt(i);
    or |= c;
    if (c >= 65 && c <= 90) break;
  }
  if (i === n) return { s: s, cap: n };
  if (or < 128) {
    for (let k = i + 1; k < n; k++) or |= s.charCodeAt(k);
    if (or < 128) return { s: s.toLowerCase(), cap: n };
  }
  if (_nstr_lo_buf === null) _nstr_lo_buf = new Uint16Array(1024);
  const buf = _nstr_lo_buf;
  if (n <= 1024) {
    for (let k = 0; k < i; k++) buf[k] = s.charCodeAt(k);
    for (let k = i; k < n; k++) {
      const c = s.charCodeAt(k);
      buf[k] = c >= 65 && c <= 90 ? c | 32 : c;
    }
    return { s: String.fromCharCode.apply(null, buf.subarray(0, n)), cap: n };
  }
  let out = i > 0 ? s.slice(0, i) : "";
  for (let at = i; at < n; at += 1024) {
    const end = at + 1024 < n ? at + 1024 : n;
    const m = end - at;
    for (let k = 0; k < m; k++) {
      const c = s.charCodeAt(at + k);
      buf[k] = c >= 65 && c <= 90 ? c | 32 : c;
    }
    out += String.fromCharCode.apply(null, buf.subarray(0, m));
  }
  return { s: out, cap: n };
};
let _nstr_lo_buf = null;

globalThis.__rt.nstr_ascii_upper = (s) => {
  const n = s.length;
  let i = 0;
  let or = 0;
  for (; i < n; i++) {
    const c = s.charCodeAt(i);
    or |= c;
    if (c >= 97 && c <= 122) break;
  }
  if (i === n) return { s: s, cap: n };
  if (or < 128) {
    for (let k = i + 1; k < n; k++) or |= s.charCodeAt(k);
    if (or < 128) return { s: s.toUpperCase(), cap: n };
  }
  if (_nstr_hi_buf === null) _nstr_hi_buf = new Uint16Array(1024);
  const buf = _nstr_hi_buf;
  if (n <= 1024) {
    for (let k = 0; k < i; k++) buf[k] = s.charCodeAt(k);
    for (let k = i; k < n; k++) {
      const c = s.charCodeAt(k);
      buf[k] = c >= 97 && c <= 122 ? c & ~32 : c;
    }
    return { s: String.fromCharCode.apply(null, buf.subarray(0, n)), cap: n };
  }
  let out = i > 0 ? s.slice(0, i) : "";
  for (let at = i; at < n; at += 1024) {
    const end = at + 1024 < n ? at + 1024 : n;
    const m = end - at;
    for (let k = 0; k < m; k++) {
      const c = s.charCodeAt(at + k);
      buf[k] = c >= 97 && c <= 122 ? c & ~32 : c;
    }
    out += String.fromCharCode.apply(null, buf.subarray(0, m));
  }
  return { s: out, cap: n };
};
let _nstr_hi_buf = null;

globalThis.__rt.nstr_repeat = (s, n) => {
  const len = s.length;
  if (len > 0 && n > 0 && len * n > 2147483647) {
    globalThis.__rt._cap_overflow();
  }
  let r;
  try {
    r = s.repeat(n);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) globalThis.__rt._cap_overflow();
    throw e;
  }
  return { s: r, cap: r.length };
};

// Every code unit is an unsigned UTF-8 byte (0..=255), so native JS lexicographic
// comparison and bounded String.prototype.{indexOf,lastIndexOf} are exact.

globalThis.__rt.bstr_find_char = (s, start, end, ch) => {
  if (start < 0 || end > s.length) return 4294967295;
  if (ch < 128) {
    const len = end - start;
    if (len <= 0) return 4294967295;
    if (len <= 64) {
      for (let i = start; i < end; i++) if (s.charCodeAt(i) === ch) return i;
      return 4294967295;
    }
    const p = String.fromCharCode(ch);
    if (end === s.length) {
      const i = s.indexOf(p, start);
      return i === -1 ? 4294967295 : i;
    }
    const i = s.slice(start, end).indexOf(p);
    return i === -1 ? 4294967295 : start + i;
  }
  const p = globalThis.__rt.bstr_char(ch);
  if (end - start < p.length) return 4294967295;
  if (end === s.length) {
    const i = s.indexOf(p, start);
    return i === -1 ? 4294967295 : i;
  }
  const i = s.slice(start, end).indexOf(p);
  return i === -1 ? 4294967295 : start + i;
};

globalThis.__rt.bstr_rfind_char = (s, start, end, ch) => {
  if (start < 0 || end > s.length) return 4294967295;
  if (ch < 128) {
    const len = end - start;
    if (len <= 0) return 4294967295;
    if (len <= 64) {
      for (let i = end - 1; i >= start; i--) if (s.charCodeAt(i) === ch) return i;
      return 4294967295;
    }
    const p = String.fromCharCode(ch);
    if (start === 0) {
      const i = s.lastIndexOf(p, end - 1);
      return i === -1 ? 4294967295 : i;
    }
    const i = s.slice(start, end).lastIndexOf(p);
    return i === -1 ? 4294967295 : start + i;
  }
  const p = globalThis.__rt.bstr_char(ch);
  const lim = end - p.length;
  if (lim < start) return 4294967295;
  if (start === 0) {
    const i = s.lastIndexOf(p, lim);
    return i === -1 ? 4294967295 : i;
  }
  const i = s.slice(start, end).lastIndexOf(p);
  return i === -1 ? 4294967295 : start + i;
};

globalThis.__rt.bstr_find_str = (s, start, end, p) => {
  const plen = p.length;
  const len = end - start;
  if (plen === 0 || start < 0 || end > s.length || len < plen) return 4294967295;
  if (plen === 1 && len <= 64) {
    const b = p.charCodeAt(0);
    for (let i = start; i < end; i++) if (s.charCodeAt(i) === b) return i;
    return 4294967295;
  }
  if (end === s.length) {
    const i = s.indexOf(p, start);
    return i === -1 ? 4294967295 : i;
  }
  const i = s.slice(start, end).indexOf(p);
  return i === -1 ? 4294967295 : start + i;
};

globalThis.__rt.bstr_rfind_str = (s, start, end, p) => {
  const plen = p.length;
  const lim = end - plen;
  if (plen === 0 || start < 0 || end > s.length || lim < start) return 4294967295;
  if (plen === 1 && end - start <= 64) {
    const b = p.charCodeAt(0);
    for (let i = end - 1; i >= start; i--) if (s.charCodeAt(i) === b) return i;
    return 4294967295;
  }
  if (start === 0) {
    const i = s.lastIndexOf(p, lim);
    return i === -1 ? 4294967295 : i;
  }
  const i = s.slice(start, end).lastIndexOf(p);
  return i === -1 ? 4294967295 : start + i;
};

// Bounded byte search on a flat Uint8Array or plain JS Array slice. Returns the
// relative index in `0..len` on hit or `-1` on miss; guards `len <= 0` before
// touching `buf` because empty slices may carry a dangling numeric alignment.
globalThis.__rt.slice_index_of_u8 = (buf, off, len, byte) => {
  if (len <= 0) return -1;
  const end = off + len;
  if (len <= 64) {
    for (let i = off; i < end; i++) if (buf[i] === byte) return i - off;
    return -1;
  }
  if (end === buf.length) {
    const i = buf.indexOf(byte, off);
    return i === -1 ? -1 : i - off;
  }
  if (ArrayBuffer.isView(buf) && !(buf instanceof DataView)) {
    return buf.subarray(off, end).indexOf(byte);
  }
  for (let i = off; i < end; i++) if (buf[i] === byte) return i - off;
  return -1;
};

// Mires v4 Phase 3 universal flat `Vec<T, Global>` helpers (`ReleaseSpeed` + `Default` allocator
// + `!byte_views` + `!non_rc_raw_alloc_reachable`).
globalThis.__rt._nv_ctors = [
  Uint8Array,
  Int8Array,
  Uint16Array,
  Int16Array,
  Uint32Array,
  Int32Array,
  Float32Array,
  Float64Array,
];
globalThis.__rt._nv_et_bufs = [];
globalThis.__rt._nv_et = (k) => {
  let b = globalThis.__rt._nv_et_bufs[k];
  if (b === undefined) {
    const Ctor = globalThis.__rt._nv_ctors[k];
    b = new Ctor(0);
    globalThis.__rt._nv_et_bufs[k] = b;
    globalThis.__rt._dangling_of.set(b, Ctor.BYTES_PER_ELEMENT);
    _has_dangling = true;
  }
  return b;
};
globalThis.__rt._nv_ea = (align) => {
  let buf = globalThis.__rt._dangling_bufs[align];
  if (buf === undefined) {
    buf = Object.freeze([]);
    globalThis.__rt._dangling_bufs[align] = buf;
    globalThis.__rt._dangling_of.set(buf, align);
    _has_dangling = true;
  }
  return buf;
};
globalThis.__rt.arr_repeat = (n, v) => {
  if (n > 0x2000000) throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  if (n > 4096) return new Array(n).fill(v);
  const a = [];
  for (let i = 0; i < n; i++) a.push(v);
  return a;
};
globalThis.__rt.arr_repeat_fn = (n, f) => {
  if (n > 0x2000000) throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  const a = [];
  for (let i = 0; i < n; i++) a.push(f());
  return a;
};
globalThis.__rt._mk_arr = (n) => {
  if (n <= 0) return [];
  if (n > 0x2000000 || !Number.isFinite(n)) {
    throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  }
  switch (n) {
    case 1: return [undefined];
    case 2: return [undefined, undefined];
    case 3: return [undefined, undefined, undefined];
    case 4: return [undefined, undefined, undefined, undefined];
    case 5: return [undefined, undefined, undefined, undefined, undefined];
    case 6: return [undefined, undefined, undefined, undefined, undefined, undefined];
    case 7: return [undefined, undefined, undefined, undefined, undefined, undefined, undefined];
    case 8: return [undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined];
  }
  if (n > 4096) return new Array(n).fill(undefined);
  if (_mk_arr_tpl === null) {
    const t = [];
    for (let i = 0; i < 64; i++) t.push(undefined);
    _mk_arr_tpl = t;
  }
  while (_mk_arr_tpl.length < n) {
    const cap = _mk_arr_tpl.length * 2;
    const lim = cap > 4096 ? 4096 : cap;
    for (let i = _mk_arr_tpl.length; i < lim; i++) _mk_arr_tpl.push(undefined);
  }
  return _mk_arr_tpl.slice(0, n);
};
let _mk_arr_tpl = null;
globalThis.__rt._grow_arr = (a, next) => {
  if (next > 0x2000000 || !Number.isFinite(next)) {
    throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  }
  for (let i = a.length; i < next; i++) a.push(undefined);
  if (globalThis.__rt._addr_on_grow !== null) globalThis.__rt._addr_on_grow(a, -1);
};
globalThis.__rt._bc_buf = new ArrayBuffer(8);
globalThis.__rt._bc_f32 = new Float32Array(globalThis.__rt._bc_buf);
globalThis.__rt._bc_u32 = new Uint32Array(globalThis.__rt._bc_buf);
globalThis.__rt._bc_i32 = new Int32Array(globalThis.__rt._bc_buf);
globalThis.__rt._bc_f64 = new Float64Array(globalThis.__rt._bc_buf);
globalThis.__rt._pod_dv = new DataView(new ArrayBuffer(64));
globalThis.__rt.nv_with_cap_arr = (cap, align, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_ea(align), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: globalThis.__rt._mk_arr(cap), len: 0 };
};
globalThis.__rt.nv_zeroed_arr = (n, align, maxElems, val) => {
  if (n === 0) return { buf: globalThis.__rt._nv_ea(align), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  if (n > 0x2000000) throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  if (n > 4096) return { buf: new Array(n).fill(val), len: n };
  const b = [];
  for (let i = 0; i < n; i++) b.push(val);
  return { buf: b, len: n };
};
globalThis.__rt.nv_zeroed_arr_fn = (n, align, maxElems, mk) => {
  if (n === 0) return { buf: globalThis.__rt._nv_ea(align), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  if (n > 0x2000000) throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  const b = [];
  for (let i = 0; i < n; i++) b.push(mk());
  return { buf: b, len: n };
};
globalThis.__rt.nv_zeroed_arr_fn_tracked = (n, align, maxElems, mk) => {
  if (n === 0) return { buf: globalThis.__rt._nv_ea(align), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  if (n > 0x2000000) throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  const b = [];
  for (let i = 0; i < n; i++) {
    const e = mk();
    b.push(e);
    if (e !== null && typeof e === "object" && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(e, { $b: b, $o: i });
  }
  return { buf: b, len: n };
};
globalThis.__rt.nv_zeroed_arr_p = (n, maxElems, val) => {
  if (n > maxElems) globalThis.__rt._cap_overflow();
  if (n > 0x2000000) throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  if (n > 4096) return { buf: new Array(n).fill(val), len: n };
  const b = [];
  for (let i = 0; i < n; i++) b.push(val);
  return { buf: b, len: n };
};
globalThis.__rt.nv_zeroed_arr_fn_p = (n, maxElems, mk) => {
  if (n > maxElems) globalThis.__rt._cap_overflow();
  if (n > 0x2000000) throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  const b = [];
  for (let i = 0; i < n; i++) b.push(mk());
  return { buf: b, len: n };
};
globalThis.__rt.nv_zeroed_arr_fn_tracked_p = (n, maxElems, mk) => {
  if (n > maxElems) globalThis.__rt._cap_overflow();
  if (n > 0x2000000) throw __rt.abort_error(new RangeError("mires: allocation exceeds JS array limit"));
  const b = [];
  for (let i = 0; i < n; i++) {
    const e = mk();
    b.push(e);
    if (e !== null && typeof e === "object" && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(e, { $b: b, $o: i });
  }
  return { buf: b, len: n };
};
globalThis.__rt.nv_box_track_arr = (b) => {
  if (globalThis.__rt._boxes !== null) {
    for (let i = 0; i < b.length; i++) {
      const x = b[i];
      if (x !== null && typeof x === "object") globalThis.__rt._boxes.set(x, { $b: b, $o: i });
    }
  }
  return b;
};
globalThis.__rt.nv_box_track_slot = (b, i, x) => {
  b[i] = x;
  if (x !== null && typeof x === "object" && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(x, { $b: b, $o: i });
};
globalThis.__rt._nv_alias_of = null;
globalThis.__rt._nv_transfer_identity = (src, dst) => {
  if (src === dst) return;
  if (globalThis.__rt._nv_alias_of === null) globalThis.__rt._nv_alias_of = new WeakMap();
  globalThis.__rt._nv_alias_of.set(src, dst);
  if (globalThis.__rt._addr_on_transfer !== null) globalThis.__rt._addr_on_transfer(src, dst);
};
globalThis.__rt.nv_from_raw_ta = (ptr, len, cap, k) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(k), len: 0 };
  const Ctor = globalThis.__rt._nv_ctors[k];
  if (
    ptr &&
    typeof ptr === "object" &&
    ptr.$o === 0 &&
    ptr.$b instanceof Ctor &&
    ptr.$b.length === cap
  ) {
    return { buf: ptr.$b, len: len };
  }
  const nb = new Ctor(cap);
  if (len > 0) {
    const src = ptr.$b;
    const off = ptr.$o | 0;
    for (let i = 0; i < len; i++) nb[i] = src[off + i];
  }
  if (
    ptr &&
    typeof ptr === "object" &&
    ptr.$o === 0 &&
    ptr.$s === undefined &&
    ptr.$pr === undefined &&
    ptr.$bo === undefined &&
    ptr.$f === undefined &&
    ptr.$b !== null &&
    typeof ptr.$b === "object" &&
    (!_has_views || ptr.$b[globalThis.__rt._view_sym] === undefined) &&
    !(_has_dangling && ptr.$b.length === 0 && globalThis.__rt._dangling_of.has(ptr.$b))
  ) {
    globalThis.__rt._nv_transfer_identity(ptr.$b, nb);
  }
  return { buf: nb, len: len };
};
globalThis.__rt.nv_from_raw_arr = (ptr, len, cap, align) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_ea(align), len: 0 };
  if (
    ptr &&
    typeof ptr === "object" &&
    ptr.$o === 0 &&
    Array.isArray(ptr.$b) &&
    ptr.$b.length === cap
  ) {
    return { buf: ptr.$b, len: len };
  }
  const nb = globalThis.__rt._mk_arr(cap);
  if (len > 0) {
    const src = ptr.$b;
    const off = ptr.$o | 0;
    for (let i = 0; i < len; i++) nb[i] = src[off + i];
  }
  if (
    ptr &&
    typeof ptr === "object" &&
    ptr.$o === 0 &&
    ptr.$s === undefined &&
    ptr.$pr === undefined &&
    ptr.$bo === undefined &&
    ptr.$f === undefined &&
    ptr.$b !== null &&
    typeof ptr.$b === "object" &&
    (!_has_views || ptr.$b[globalThis.__rt._view_sym] === undefined) &&
    !(_has_dangling && ptr.$b.length === 0 && globalThis.__rt._dangling_of.has(ptr.$b))
  ) {
    globalThis.__rt._nv_transfer_identity(ptr.$b, nb);
  }
  return { buf: nb, len: len };
};
globalThis.__rt._nv_next_cap = (old, req, minCap, exact, maxElems) => {
  if (exact) return req;
  let next = old * 2;
  if (req > next) next = req;
  if (minCap > next) next = minCap;
  return next > maxElems ? maxElems : next;
};
globalThis.__rt.nv_grow_one_arr = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const next = globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems);
  if (old === 0) v.buf = globalThis.__rt._mk_arr(next);
  else globalThis.__rt._grow_arr(v.buf, next);
};
globalThis.__rt.nv_reserve_arr = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const next = globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems);
  if (old === 0) v.buf = globalThis.__rt._mk_arr(next);
  else globalThis.__rt._grow_arr(v.buf, next);
};
globalThis.__rt.nv_try_reserve_ta = (v, used, add, minCap, exact, k, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return true;
  if (req > maxElems) return false;
  const Ctor = globalThis.__rt._nv_ctors[k];
  let nb;
  try {
    nb = new Ctor(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return false;
    throw globalThis.__rt.abort_error(e);
  }
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
  return true;
};
globalThis.__rt.nv_try_reserve_arr = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return true;
  if (req > maxElems) return false;
  const next = globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems);
  if (next > 0x2000000 || !Number.isFinite(next)) return false;
  try {
    if (old === 0) v.buf = globalThis.__rt._mk_arr(next);
    else globalThis.__rt._grow_arr(v.buf, next);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return false;
    throw globalThis.__rt.abort_error(e);
  }
  return true;
};
globalThis.__rt.nv_shrink_ta = (v, target, k) => {
  if (target >= v.buf.length) return;
  v.buf = target === 0 ? globalThis.__rt._nv_et(k) : v.buf.slice(0, target);
};
globalThis.__rt.nv_shrink_arr = (v, target, align) => {
  if (target >= v.buf.length) return;
  if (target === 0) v.buf = globalThis.__rt._nv_ea(align);
  else v.buf.length = target;
};
globalThis.__rt.nstr_into_nvec = (s) => {
  const str = s.s;
  const len = str.length;
  const cap = s.cap > len ? s.cap : len;
  if (cap === 0) return { buf: globalThis.__rt._nv_et(0), len: 0 };
  const buf = new Uint8Array(cap);
  for (let i = 0; i < len; i++) buf[i] = str.charCodeAt(i);
  return { buf: buf, len: len };
};

// Mires v5 Phase 1B monomorphic per-TypedArray-kind constructors & grow/reserve helpers
// (each is a top-level `__rt.<name>` assignment so `mires-runtime` tree-shakes unused kinds).
globalThis.__rt.nv_with_cap_u8 = (cap, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(0), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Uint8Array(cap), len: 0 };
};
globalThis.__rt.nv_with_cap_i8 = (cap, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(1), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Int8Array(cap), len: 0 };
};
globalThis.__rt.nv_with_cap_u16 = (cap, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(2), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Uint16Array(cap), len: 0 };
};
globalThis.__rt.nv_with_cap_i16 = (cap, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(3), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Int16Array(cap), len: 0 };
};
globalThis.__rt.nv_with_cap_u32 = (cap, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(4), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Uint32Array(cap), len: 0 };
};
globalThis.__rt.nv_with_cap_i32 = (cap, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(5), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Int32Array(cap), len: 0 };
};
globalThis.__rt.nv_with_cap_f32 = (cap, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(6), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Float32Array(cap), len: 0 };
};
globalThis.__rt.nv_with_cap_f64 = (cap, maxElems) => {
  if (cap === 0) return { buf: globalThis.__rt._nv_et(7), len: 0 };
  if (cap > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Float64Array(cap), len: 0 };
};

globalThis.__rt.nv_zeroed_u8 = (n, maxElems) => {
  if (n === 0) return { buf: globalThis.__rt._nv_et(0), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Uint8Array(n), len: n };
};
globalThis.__rt.nv_zeroed_i8 = (n, maxElems) => {
  if (n === 0) return { buf: globalThis.__rt._nv_et(1), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Int8Array(n), len: n };
};
globalThis.__rt.nv_zeroed_u16 = (n, maxElems) => {
  if (n === 0) return { buf: globalThis.__rt._nv_et(2), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Uint16Array(n), len: n };
};
globalThis.__rt.nv_zeroed_i16 = (n, maxElems) => {
  if (n === 0) return { buf: globalThis.__rt._nv_et(3), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Int16Array(n), len: n };
};
globalThis.__rt.nv_zeroed_u32 = (n, maxElems) => {
  if (n === 0) return { buf: globalThis.__rt._nv_et(4), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Uint32Array(n), len: n };
};
globalThis.__rt.nv_zeroed_i32 = (n, maxElems) => {
  if (n === 0) return { buf: globalThis.__rt._nv_et(5), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Int32Array(n), len: n };
};
globalThis.__rt.nv_zeroed_f32 = (n, maxElems) => {
  if (n === 0) return { buf: globalThis.__rt._nv_et(6), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Float32Array(n), len: n };
};
globalThis.__rt.nv_zeroed_f64 = (n, maxElems) => {
  if (n === 0) return { buf: globalThis.__rt._nv_et(7), len: 0 };
  if (n > maxElems) globalThis.__rt._cap_overflow();
  return { buf: new Float64Array(n), len: n };
};

globalThis.__rt.nv_grow_u8 = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Uint8Array(globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_grow_i8 = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Int8Array(globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_grow_u16 = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Uint16Array(globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_grow_i16 = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Int16Array(globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_grow_u32 = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Uint32Array(globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_grow_i32 = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Int32Array(globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_grow_f32 = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Float32Array(globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_grow_f64 = (v, minCap, maxElems) => {
  const old = v.buf.length, req = old + 1;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Float64Array(globalThis.__rt._nv_next_cap(old, req, minCap, false, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};

globalThis.__rt.nv_reserve_u8 = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Uint8Array(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_reserve_i8 = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Int8Array(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_reserve_u16 = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Uint16Array(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_reserve_i16 = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Int16Array(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_reserve_u32 = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Uint32Array(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_reserve_i32 = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Int32Array(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_reserve_f32 = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Float32Array(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
globalThis.__rt.nv_reserve_f64 = (v, used, add, minCap, exact, maxElems) => {
  const old = v.buf.length, req = used + add;
  if (req <= old) return;
  if (req > maxElems) globalThis.__rt._cap_overflow();
  const nb = new Float64Array(globalThis.__rt._nv_next_cap(old, req, minCap, exact, maxElems));
  if (old > 0) nb.set(v.buf);
  v.buf = nb;
};
// Bijective lossless UTF-16 key encoder for native JS Map/Set over `&[u16]` / `Vec<u16>`.
globalThis.__rt.u16_key = (buf, off, len) => {
  if (len <= 0) return "";
  if (len <= 8) {
    switch (len) {
      case 1: return String.fromCharCode(buf[off]);
      case 2: return String.fromCharCode(buf[off], buf[off + 1]);
      case 3: return String.fromCharCode(buf[off], buf[off + 1], buf[off + 2]);
      case 4: return String.fromCharCode(buf[off], buf[off + 1], buf[off + 2], buf[off + 3]);
      case 5: return String.fromCharCode(buf[off], buf[off + 1], buf[off + 2], buf[off + 3], buf[off + 4]);
      case 6: return String.fromCharCode(buf[off], buf[off + 1], buf[off + 2], buf[off + 3], buf[off + 4], buf[off + 5]);
      case 7: return String.fromCharCode(buf[off], buf[off + 1], buf[off + 2], buf[off + 3], buf[off + 4], buf[off + 5], buf[off + 6]);
      default: return String.fromCharCode(buf[off], buf[off + 1], buf[off + 2], buf[off + 3], buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]);
    }
  }
  if (buf instanceof Uint16Array) {
    if (len <= 4096) return String.fromCharCode.apply(null, buf.subarray(off, off + len));
    let out = "";
    for (let at = 0; at < len; at += 4096) {
      const end = at + 4096 < len ? at + 4096 : len;
      out += String.fromCharCode.apply(null, buf.subarray(off + at, off + end));
    }
    return out;
  }
  let out = "";
  for (let at = 0; at < len; at += 1024) {
    const end = at + 1024 < len ? at + 1024 : len;
    const chunk = [];
    for (let i = 0, m = end - at; i < m; i++) chunk.push(buf[off + at + i]);
    out += String.fromCharCode.apply(null, chunk);
  }
  return out;
};

// Tier-1 Flat TypedArray Open-Addressed Hash Tables (7-bit Swiss ctrl tags, 75% max load,
// per-table randomized mix32 hash). `kKind`: 0=Uint32Array, 1=Int32Array, 2=Float64Array (48-bit).
// `vKind`: -1=none (Set/ZST), 0..7=TypedArray (u8,i8,u16,i16,u32,i32,f32,f64), 8=JS Array.
globalThis.__rt._t1_alloc = (kKind, vKind, cap) => {
  if (cap === 0) {
    const k = kKind === 0 ? _t1_eu32 : kKind === 1 ? _t1_ei32 : _t1_ef64;
    const v = vKind < 0 ? null : vKind === 8 ? _t1_earr : globalThis.__rt._nv_et(vKind);
    return { c: _t1_ec, k, v };
  }
  const c = new Uint8Array(cap);
  const k = kKind === 0 ? new Uint32Array(cap) : kKind === 1 ? new Int32Array(cap) : new Float64Array(cap);
  let v = null;
  if (vKind >= 0) {
    if (vKind === 8) v = globalThis.__rt._mk_arr(cap);
    else {
      switch (vKind) {
        case 0: v = new Uint8Array(cap); break;
        case 1: v = new Int8Array(cap); break;
        case 2: v = new Uint16Array(cap); break;
        case 3: v = new Int16Array(cap); break;
        case 4: v = new Uint32Array(cap); break;
        case 5: v = new Int32Array(cap); break;
        case 6: v = new Float32Array(cap); break;
        default: v = new Float64Array(cap); break;
      }
    }
  }
  return { c, k, v };
};
const _t1_ec = new Uint8Array(0);
const _t1_eu32 = new Uint32Array(0);
const _t1_ei32 = new Int32Array(0);
const _t1_ef64 = new Float64Array(0);
const _t1_earr = [];
let _t1_seed = ((Math.random() * 0x100000000) >>> 0) || 0x9e3779b9;

globalThis.__rt._t1_grow = (m, kKind, vKind, minCap) => {
  if (minCap > 0x3fffffff) globalThis.__rt._cap_overflow();
  let newCap = 8;
  while (newCap < minCap) newCap <<= 1;
  const oldC = m.c;
  const oldK = m.k;
  const oldV = m.v;
  const oldCap = oldC.length;
  const next = globalThis.__rt._t1_alloc(kKind, vKind, newCap);
  const c = next.c;
  const k = next.k;
  const v = next.v;
  const mask = newCap - 1;
  const s = m.s;
  const hasV = v !== null;
  if (kKind === 0) {
    for (let i = 0; i < oldCap; i++) {
      if (oldC[i] < 128) continue;
      const key = oldK[i];
      let h = (key ^ s) | 0;
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
      h = (h ^ (h >>> 16)) >>> 0;
      let dst = h & mask;
      while (c[dst] !== 0) dst = (dst + 1) & mask;
      c[dst] = 0x80 | (h >>> 25);
      k[dst] = key;
      if (hasV) v[dst] = oldV[i];
    }
  } else if (kKind === 1) {
    for (let i = 0; i < oldCap; i++) {
      if (oldC[i] < 128) continue;
      const key = oldK[i];
      let h = (key ^ s) | 0;
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
      h = (h ^ (h >>> 16)) >>> 0;
      let dst = h & mask;
      while (c[dst] !== 0) dst = (dst + 1) & mask;
      c[dst] = 0x80 | (h >>> 25);
      k[dst] = key;
      if (hasV) v[dst] = oldV[i];
    }
  } else {
    for (let i = 0; i < oldCap; i++) {
      if (oldC[i] < 128) continue;
      const key = oldK[i];
      const lo = key >>> 0;
      const hi = ((key - lo) * 2.3283064365386963e-10) | 0;
      let h = (lo ^ Math.imul((hi ^ s) | 0, 0x9e3779b1)) | 0;
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
      h = (h ^ (h >>> 16)) >>> 0;
      let dst = h & mask;
      while (c[dst] !== 0) dst = (dst + 1) & mask;
      c[dst] = 0x80 | (h >>> 25);
      k[dst] = key;
      if (hasV) v[dst] = oldV[i];
    }
  }
  m.c = c;
  m.k = k;
  m.v = v;
  m.m = mask;
  m.tomb = 0;
};

globalThis.__rt.t1_new = (kKind, vKind, cap) => {
  if (cap > 0x2fffffff) globalThis.__rt._cap_overflow();
  _t1_seed = (Math.imul(_t1_seed, 1664525) + 1013904223) | 0;
  // Keep `m.s` within 31-bit signed Smi range so `m` never transitions its map to HeapNumber.
  const s = _t1_seed >> 1;
  let n = 0;
  if (cap !== 0) {
    const need = Math.ceil((cap * 4) / 3) + 1;
    n = 8;
    while (n < need) n <<= 1;
  }
  const a = globalThis.__rt._t1_alloc(kKind, vKind, n);
  return { c: a.c, k: a.k, v: a.v, m: n - 1, size: 0, tomb: 0, s };
};

globalThis.__rt.t1_find_u32 = (m, key) => {
  const mask = m.m;
  if (mask < 0 || m.size === 0) return -1;
  let h = (key ^ m.s) | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  const tag = 0x80 | (h >>> 25);
  const c = m.c;
  const k = m.k;
  let idx = h & mask;
  while (true) {
    const b = c[idx];
    if (b === 0) return -1;
    if (b === tag && k[idx] === key) return idx;
    idx = (idx + 1) & mask;
  }
};

globalThis.__rt.t1_find_i32 = (m, key) => {
  const mask = m.m;
  if (mask < 0 || m.size === 0) return -1;
  let h = (key ^ m.s) | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  const tag = 0x80 | (h >>> 25);
  const c = m.c;
  const k = m.k;
  let idx = h & mask;
  while (true) {
    const b = c[idx];
    if (b === 0) return -1;
    if (b === tag && k[idx] === key) return idx;
    idx = (idx + 1) & mask;
  }
};

globalThis.__rt.t1_find_f64 = (m, key) => {
  const mask = m.m;
  if (mask < 0 || m.size === 0) return -1;
  const lo = key >>> 0;
  const hi = ((key - lo) * 2.3283064365386963e-10) | 0;
  let h = (lo ^ Math.imul((hi ^ m.s) | 0, 0x9e3779b1)) | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  const tag = 0x80 | (h >>> 25);
  const c = m.c;
  const k = m.k;
  let idx = h & mask;
  while (true) {
    const b = c[idx];
    if (b === 0) return -1;
    if (b === tag && k[idx] === key) return idx;
    idx = (idx + 1) & mask;
  }
};

globalThis.__rt.t1_put_u32 = (m, key, vKind) => {
  let mask = m.m;
  if ((m.size + m.tomb) * 4 >= (mask + 1) * 3) {
    const cap = mask + 1;
    const target = cap === 0 ? 8 : m.size * 2 < cap ? cap : cap * 2;
    globalThis.__rt._t1_grow(m, 0, vKind, target);
    mask = m.m;
  }
  let h = (key ^ m.s) | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  const tag = 0x80 | (h >>> 25);
  const c = m.c;
  const k = m.k;
  let idx = h & mask;
  let firstTomb = -1;
  while (true) {
    const b = c[idx];
    if (b === 0) {
      const dst = firstTomb >= 0 ? firstTomb : idx;
      if (firstTomb >= 0) m.tomb--;
      c[dst] = tag;
      k[dst] = key;
      m.size++;
      return ~dst;
    }
    if (b === 1) {
      if (firstTomb < 0) firstTomb = idx;
    } else if (b === tag && k[idx] === key) {
      return idx;
    }
    idx = (idx + 1) & mask;
  }
};

globalThis.__rt.t1_put_i32 = (m, key, vKind) => {
  let mask = m.m;
  if ((m.size + m.tomb) * 4 >= (mask + 1) * 3) {
    const cap = mask + 1;
    const target = cap === 0 ? 8 : m.size * 2 < cap ? cap : cap * 2;
    globalThis.__rt._t1_grow(m, 1, vKind, target);
    mask = m.m;
  }
  let h = (key ^ m.s) | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  const tag = 0x80 | (h >>> 25);
  const c = m.c;
  const k = m.k;
  let idx = h & mask;
  let firstTomb = -1;
  while (true) {
    const b = c[idx];
    if (b === 0) {
      const dst = firstTomb >= 0 ? firstTomb : idx;
      if (firstTomb >= 0) m.tomb--;
      c[dst] = tag;
      k[dst] = key;
      m.size++;
      return ~dst;
    }
    if (b === 1) {
      if (firstTomb < 0) firstTomb = idx;
    } else if (b === tag && k[idx] === key) {
      return idx;
    }
    idx = (idx + 1) & mask;
  }
};

globalThis.__rt.t1_put_f64 = (m, key, vKind) => {
  let mask = m.m;
  if ((m.size + m.tomb) * 4 >= (mask + 1) * 3) {
    const cap = mask + 1;
    const target = cap === 0 ? 8 : m.size * 2 < cap ? cap : cap * 2;
    globalThis.__rt._t1_grow(m, 2, vKind, target);
    mask = m.m;
  }
  const lo = key >>> 0;
  const hi = ((key - lo) * 2.3283064365386963e-10) | 0;
  let h = (lo ^ Math.imul((hi ^ m.s) | 0, 0x9e3779b1)) | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  const tag = 0x80 | (h >>> 25);
  const c = m.c;
  const k = m.k;
  let idx = h & mask;
  let firstTomb = -1;
  while (true) {
    const b = c[idx];
    if (b === 0) {
      const dst = firstTomb >= 0 ? firstTomb : idx;
      if (firstTomb >= 0) m.tomb--;
      c[dst] = tag;
      k[dst] = key;
      m.size++;
      return ~dst;
    }
    if (b === 1) {
      if (firstTomb < 0) firstTomb = idx;
    } else if (b === tag && k[idx] === key) {
      return idx;
    }
    idx = (idx + 1) & mask;
  }
};

globalThis.__rt.t1_del_u32 = (m, key) => {
  const idx = globalThis.__rt.t1_find_u32(m, key);
  if (idx < 0) return -1;
  m.c[idx] = 1;
  m.size--;
  m.tomb++;
  return idx;
};

globalThis.__rt.t1_del_i32 = (m, key) => {
  const idx = globalThis.__rt.t1_find_i32(m, key);
  if (idx < 0) return -1;
  m.c[idx] = 1;
  m.size--;
  m.tomb++;
  return idx;
};

globalThis.__rt.t1_del_f64 = (m, key) => {
  const idx = globalThis.__rt.t1_find_f64(m, key);
  if (idx < 0) return -1;
  m.c[idx] = 1;
  m.size--;
  m.tomb++;
  return idx;
};

globalThis.__rt.t1_clear = (m, isJsArr) => {
  if (m.size === 0 && m.tomb === 0) return;
  m.c.fill(0);
  if (isJsArr && m.v !== null) m.v.fill(undefined);
  m.size = 0;
  m.tomb = 0;
};

globalThis.__rt.t1_reserve = (m, kKind, vKind, add) => {
  if (m.size + add > 0x2fffffff) globalThis.__rt._cap_overflow();
  const cap = m.m + 1;
  const need = Math.ceil(((m.size + add) * 4) / 3) + 1;
  if (need > cap || (m.size + m.tomb + add) * 4 >= cap * 3) {
    globalThis.__rt._t1_grow(m, kKind, vKind, need > cap ? need : cap);
  }
};

globalThis.__rt.t1_clone = (m, kKind, vKind, valCloneFn) => {
  if (m.m < 0) return globalThis.__rt.t1_new(kKind, vKind, 0);
  const c = m.c.slice();
  const k = m.k.slice();
  let v = null;
  if (m.v !== null) {
    if (vKind === 8) {
      const ov = m.v;
      const len = ov.length;
      v = globalThis.__rt._mk_arr(len);
      if (valCloneFn) {
        for (let i = 0; i < len; i++) {
          if (c[i] >= 128) v[i] = valCloneFn(ov[i]);
        }
      } else {
        for (let i = 0; i < len; i++) {
          if (c[i] >= 128) v[i] = ov[i];
        }
      }
    } else {
      v = m.v.slice();
    }
  }
  return { c, k, v, m: m.m, size: m.size, tomb: m.tomb, s: m.s };
};

globalThis.__rt.t1_next_slot = (m, i) => {
  const c = m.c;
  const n = c.length;
  while (i < n && c[i] < 128) i++;
  return i < n ? i : -1;
};

// Hybrid Managed B-Tree (`size <= 32` single flat leaf -> B=16 B-Tree, MIN=15, MAX=32).
// Map shape: `{ r: { k, v: [...] | null, c: [...] | null }, size }`.
// `cmp`: `null` = native `<`/`>`, `1` = `utf8_cmp_utf16`, or custom `fn(a, b)`.
// Shared result tuple `_bt_r = [node, idx, oldOrRemovedVal, removedKey]`.
globalThis.__rt._bt_r = [null, 0, undefined, undefined];

globalThis.__rt._bt_cmp = (a, b, cmp) =>
  cmp === null ? (a < b ? -1 : a > b ? 1 : 0) : cmp === 1 ? globalThis.__rt.utf8_cmp_utf16(a, b) : cmp(a, b);

globalThis.__rt._bt_bs = (ks, k, cmp) => {
  let lo = 0, hi = ks.length;
  if (cmp === null) {
    while (lo < hi) {
      const mid = (lo + hi) >>> 1, mk = ks[mid];
      if (mk < k) lo = mid + 1;
      else if (mk > k) hi = mid;
      else return mid;
    }
    return ~lo;
  }
  const fn = cmp === 1 ? globalThis.__rt.utf8_cmp_utf16 : cmp;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1, d = fn(ks[mid], k);
    if (d < 0) lo = mid + 1;
    else if (d > 0) hi = mid;
    else return mid;
  }
  return ~lo;
};

globalThis.__rt._bt_left = (n, fn, fi) => {
  while (n.c !== null) { fn.push(n); fi.push(0); n = n.c[0]; }
  fn.push(n); fi.push(0);
};

globalThis.__rt._bt_right = (n, bn, bi) => {
  while (n.c !== null) { bn.push(n); bi.push(n.k.length - 1); n = n.c[n.c.length - 1]; }
  bn.push(n); bi.push(n.k.length - 1);
};

globalThis.__rt._bt_fix = (m, pn, pi) => {
  while (pn.length > 0) {
    const p = pn.pop(), idx = pi.pop(), ch = p.c[idx];
    if (ch.k.length >= 15) return;
    const hv = p.v !== null;
    if (idx > 0 && p.c[idx - 1].k.length > 15) {
      const l = p.c[idx - 1];
      ch.k.unshift(p.k[idx - 1]); p.k[idx - 1] = l.k.pop();
      if (hv) { ch.v.unshift(p.v[idx - 1]); p.v[idx - 1] = l.v.pop(); }
      if (ch.c !== null) ch.c.unshift(l.c.pop());
      return;
    }
    if (idx + 1 < p.c.length && p.c[idx + 1].k.length > 15) {
      const r = p.c[idx + 1];
      ch.k.push(p.k[idx]); p.k[idx] = r.k.shift();
      if (hv) { ch.v.push(p.v[idx]); p.v[idx] = r.v.shift(); }
      if (ch.c !== null) ch.c.push(r.c.shift());
      return;
    }
    const li = idx > 0 ? idx - 1 : idx;
    const l = p.c[li], r = p.c[li + 1];
    l.k.push(p.k[li]);
    for (let j = 0; j < r.k.length; j++) l.k.push(r.k[j]);
    if (hv) { l.v.push(p.v[li]); for (let j = 0; j < r.v.length; j++) l.v.push(r.v[j]); }
    if (l.c !== null) { for (let j = 0; j < r.c.length; j++) l.c.push(r.c[j]); }
    p.k.splice(li, 1);
    if (hv) p.v.splice(li, 1);
    p.c.splice(li + 1, 1);
    if (p === m.r && p.k.length === 0) { m.r = l; return; }
  }
};

globalThis.__rt.bt_new = (isSet) => ({ r: { k: [], v: isSet ? null : [], c: null }, size: 0 });

globalThis.__rt.bt_has = (m, k, cmp) => {
  if (m.size === 0) return false;
  let n = m.r;
  while (true) {
    const i = globalThis.__rt._bt_bs(n.k, k, cmp);
    if (i >= 0) return true;
    if (n.c === null) return false;
    n = n.c[~i];
  }
};

globalThis.__rt.bt_find = (m, k, cmp) => {
  if (m.size === 0) return false;
  let n = m.r;
  while (true) {
    const i = globalThis.__rt._bt_bs(n.k, k, cmp);
    if (i >= 0) { const out = globalThis.__rt._bt_r; out[0] = n; out[1] = i; return true; }
    if (n.c === null) return false;
    n = n.c[~i];
  }
};

globalThis.__rt.bt_get = (m, k, cmp) => {
  if (m.size === 0) return undefined;
  let n = m.r;
  while (true) {
    const i = globalThis.__rt._bt_bs(n.k, k, cmp);
    if (i >= 0) return n.v !== null ? n.v[i] : undefined;
    if (n.c === null) return undefined;
    n = n.c[~i];
  }
};

globalThis.__rt.bt_set = (m, k, v, cmp, ok) => {
  const out = globalThis.__rt._bt_r, hasOk = ok !== undefined;
  let n = m.r, pn = null, pi = null;
  while (true) {
    const len = n.k.length;
    let ins;
    if (n.c === null && (len === 0 || (cmp === null && n.k[len - 1] < k))) {
      ins = len;
    } else {
      const pos = globalThis.__rt._bt_bs(n.k, k, cmp);
      if (pos >= 0) {
        if (hasOk) { const pair = n.v[pos]; out[2] = pair[0]; pair[0] = v; }
        else if (n.v !== null) { out[2] = n.v[pos]; n.v[pos] = v; }
        else out[2] = undefined;
        out[0] = n; out[1] = pos;
        return true;
      }
      ins = ~pos;
    }
    if (n.c === null) {
      const sv = hasOk ? [v, ok] : v;
      if (ins === len) { n.k.push(k); if (n.v !== null) n.v.push(sv); }
      else { n.k.splice(ins, 0, k); if (n.v !== null) n.v.splice(ins, 0, sv); }
      m.size++;
      let tn = n, ti = ins;
      while (n.k.length > 32) {
        const rk = n.k.splice(17), pk = n.k.pop();
        let rv = null, pv = undefined;
        if (n.v !== null) { rv = n.v.splice(17); pv = n.v.pop(); }
        const right = { k: rk, v: rv, c: n.c !== null ? n.c.splice(17) : null };
        const tr = tn === n;
        if (pn === null || pn.length === 0) {
          const root = { k: [pk], v: n.v !== null ? [pv] : null, c: [n, right] };
          m.r = root;
          if (tr) { if (ti === 16) { tn = root; ti = 0; } else if (ti > 16) { tn = right; ti -= 17; } }
          break;
        }
        const p = pn.pop(), idx = pi.pop();
        p.k.splice(idx, 0, pk);
        if (p.v !== null) p.v.splice(idx, 0, pv);
        p.c.splice(idx + 1, 0, right);
        if (tr) { if (ti === 16) { tn = p; ti = idx; } else if (ti > 16) { tn = right; ti -= 17; } }
        n = p;
      }
      out[0] = tn; out[1] = ti;
      return false;
    }
    if (pn === null) { pn = []; pi = []; }
    pn.push(n); pi.push(ins);
    n = n.c[ins];
  }
};

globalThis.__rt.bt_del = (m, k, cmp) => {
  if (m.size === 0) return false;
  const out = globalThis.__rt._bt_r;
  let n = m.r, pn = null, pi = null;
  while (true) {
    const pos = globalThis.__rt._bt_bs(n.k, k, cmp);
    if (pos >= 0) {
      out[3] = n.k[pos];
      out[2] = n.v !== null ? n.v[pos] : undefined;
      if (n.c === null) {
        n.k.splice(pos, 1);
        if (n.v !== null) n.v.splice(pos, 1);
      } else {
        if (pn === null) { pn = []; pi = []; }
        pn.push(n); pi.push(pos);
        let cur = n.c[pos];
        while (cur.c !== null) {
          const lc = cur.c.length - 1;
          pn.push(cur); pi.push(lc); cur = cur.c[lc];
        }
        n.k[pos] = cur.k.pop();
        if (n.v !== null) n.v[pos] = cur.v.pop();
      }
      m.size--;
      if (pn !== null) globalThis.__rt._bt_fix(m, pn, pi);
      return true;
    }
    if (n.c === null) return false;
    const ins = ~pos;
    if (pn === null) { pn = []; pi = []; }
    pn.push(n); pi.push(ins);
    n = n.c[ins];
  }
};

globalThis.__rt.bt_first = (m) => {
  if (m.size === 0) return false;
  let n = m.r;
  while (n.c !== null) n = n.c[0];
  const out = globalThis.__rt._bt_r; out[0] = n; out[1] = 0;
  return true;
};

globalThis.__rt.bt_last = (m) => {
  if (m.size === 0) return false;
  let n = m.r;
  while (n.c !== null) n = n.c[n.c.length - 1];
  const out = globalThis.__rt._bt_r; out[0] = n; out[1] = n.k.length - 1;
  return true;
};

globalThis.__rt.bt_pop_first = (m) => {
  if (m.size === 0) return false;
  const out = globalThis.__rt._bt_r;
  let n = m.r, pn = null, pi = null;
  while (n.c !== null) {
    if (pn === null) { pn = []; pi = []; }
    pn.push(n); pi.push(0); n = n.c[0];
  }
  out[3] = n.k.shift();
  out[2] = n.v !== null ? n.v.shift() : undefined;
  m.size--;
  if (pn !== null) globalThis.__rt._bt_fix(m, pn, pi);
  return true;
};

globalThis.__rt.bt_pop_last = (m) => {
  if (m.size === 0) return false;
  const out = globalThis.__rt._bt_r;
  let n = m.r, pn = null, pi = null;
  while (n.c !== null) {
    if (pn === null) { pn = []; pi = []; }
    const lc = n.c.length - 1;
    pn.push(n); pi.push(lc); n = n.c[lc];
  }
  out[3] = n.k.pop();
  out[2] = n.v !== null ? n.v.pop() : undefined;
  m.size--;
  if (pn !== null) globalThis.__rt._bt_fix(m, pn, pi);
  return true;
};

globalThis.__rt.bt_iter_empty = () => ({ fn: [], fi: [], bn: [], bi: [], rem: 0 });

globalThis.__rt.bt_iter = (m) => {
  if (m.size === 0) return { fn: [], fi: [], bn: [], bi: [], rem: 0 };
  const r = m.r;
  if (r.c === null) return { fn: [r], fi: [0], bn: [r], bi: [r.k.length - 1], rem: m.size };
  const fn = [], fi = [], bn = [], bi = [];
  globalThis.__rt._bt_left(r, fn, fi);
  globalThis.__rt._bt_right(r, bn, bi);
  return { fn: fn, fi: fi, bn: bn, bi: bi, rem: m.size };
};

globalThis.__rt.bt_range = (m, lo, loKind, hi, hiKind, cmp) => {
  if (loKind !== 0 && hiKind !== 0) {
    const d = globalThis.__rt._bt_cmp(lo, hi, cmp);
    if (d > 0 || (d === 0 && loKind === 2 && hiKind === 2)) {
      const msg = d > 0 ? "range start is greater than range end in BTreeMap" : "range start and end are equal and excluded in BTreeMap";
      if (globalThis.__rt._unwind_panic !== null) globalThis.__rt.js_panic_error(msg);
      globalThis.__rt.js_abort(msg);
    }
    if (d === 0 && (loKind === 2 || hiKind === 2)) return { fn: [], fi: [], bn: [], bi: [], rem: 0 };
  }
  if (m.size === 0) return { fn: [], fi: [], bn: [], bi: [], rem: 0 };
  if (loKind === 0 && hiKind === 0) return globalThis.__rt.bt_iter(m);
  const fn = [], fi = [], bn = [], bi = [];
  if (loKind === 0) globalThis.__rt._bt_left(m.r, fn, fi);
  else {
    let n = m.r;
    while (true) {
      const r = globalThis.__rt._bt_bs(n.k, lo, cmp);
      if (r >= 0) {
        if (loKind === 1) { fn.push(n); fi.push(r); }
        else {
          if (r + 1 < n.k.length) { fn.push(n); fi.push(r + 1); }
          if (n.c !== null) globalThis.__rt._bt_left(n.c[r + 1], fn, fi);
        }
        break;
      }
      const ins = ~r;
      if (ins < n.k.length) { fn.push(n); fi.push(ins); }
      if (n.c === null) break;
      n = n.c[ins];
    }
  }
  if (fn.length === 0) return { fn: [], fi: [], bn: [], bi: [], rem: 0 };
  if (hiKind === 0) globalThis.__rt._bt_right(m.r, bn, bi);
  else {
    let n = m.r;
    while (true) {
      const r = globalThis.__rt._bt_bs(n.k, hi, cmp);
      if (r >= 0) {
        if (hiKind === 1) { bn.push(n); bi.push(r); }
        else {
          if (r > 0) { bn.push(n); bi.push(r - 1); }
          if (n.c !== null) globalThis.__rt._bt_right(n.c[r], bn, bi);
        }
        break;
      }
      const ins = ~r;
      if (ins > 0) { bn.push(n); bi.push(ins - 1); }
      if (n.c === null) break;
      n = n.c[ins];
    }
  }
  if (bn.length === 0) return { fn: [], fi: [], bn: [], bi: [], rem: 0 };
  if (globalThis.__rt._bt_cmp(fn[fn.length - 1].k[fi[fi.length - 1]], bn[bn.length - 1].k[bi[bi.length - 1]], cmp) > 0) {
    return { fn: [], fi: [], bn: [], bi: [], rem: 0 };
  }
  return { fn: fn, fi: fi, bn: bn, bi: bi, rem: fn.length === 1 && bn.length === 1 && fn[0] === bn[0] && (fn[0].c === null || fi[0] === bi[0]) ? bi[0] - fi[0] + 1 : -1 };
};

globalThis.__rt.bt_next = (it) => {
  const fn = it.fn, top = fn.length - 1;
  if (top < 0) return false;
  const fi = it.fi, n = fn[top], i = fi[top], out = globalThis.__rt._bt_r;
  out[0] = n; out[1] = i;
  const bn = it.bn, btop = bn.length - 1;
  if (n.c === null) {
    const nxt = i + 1;
    if (bn[btop] !== n) {
      if (it.rem > 0) it.rem--;
      if (nxt < n.k.length) fi[top] = nxt;
      else { fn.pop(); fi.pop(); }
      return true;
    }
    if (i < it.bi[btop]) {
      if (it.rem > 0) it.rem--;
      fi[top] = nxt;
      return true;
    }
    fn.length = fi.length = bn.length = it.bi.length = 0;
    if (it.rem > 0) it.rem = 0;
    return true;
  }
  if (bn[btop] === n && it.bi[btop] === i) {
    fn.length = fi.length = bn.length = it.bi.length = 0;
    if (it.rem > 0) it.rem = 0;
    return true;
  }
  if (it.rem > 0) it.rem--;
  const ch = n.c[i + 1];
  if (i + 1 < n.k.length) fi[top] = i + 1;
  else { fn.pop(); fi.pop(); }
  globalThis.__rt._bt_left(ch, fn, fi);
  return true;
};

globalThis.__rt.bt_next_back = (it) => {
  const bn = it.bn, top = bn.length - 1;
  if (top < 0) return false;
  const bi = it.bi, n = bn[top], i = bi[top], out = globalThis.__rt._bt_r;
  out[0] = n; out[1] = i;
  const fn = it.fn, ftop = fn.length - 1;
  if (n.c === null) {
    if (fn[ftop] !== n) {
      if (it.rem > 0) it.rem--;
      if (i > 0) bi[top] = i - 1;
      else { bn.pop(); bi.pop(); }
      return true;
    }
    if (i > it.fi[ftop]) {
      if (it.rem > 0) it.rem--;
      bi[top] = i - 1;
      return true;
    }
    fn.length = it.fi.length = bn.length = bi.length = 0;
    if (it.rem > 0) it.rem = 0;
    return true;
  }
  if (fn[ftop] === n && it.fi[ftop] === i) {
    fn.length = it.fi.length = bn.length = bi.length = 0;
    if (it.rem > 0) it.rem = 0;
    return true;
  }
  if (it.rem > 0) it.rem--;
  const ch = n.c[i];
  if (i > 0) bi[top] = i - 1;
  else { bn.pop(); bi.pop(); }
  globalThis.__rt._bt_right(ch, bn, bi);
  return true;
};

globalThis.__rt.bt_iter_clone = (it) => ({
  fn: it.fn.slice(), fi: it.fi.slice(), bn: it.bn.slice(), bi: it.bi.slice(), rem: it.rem,
});

globalThis.__rt.bt_iter_drop = (it, dk, dv) => {
  if (!dk && !dv) { it.fn.length = it.fi.length = it.bn.length = it.bi.length = it.rem = 0; return; }
  const out = globalThis.__rt._bt_r;
  const drain = () => {
    while (globalThis.__rt.bt_next(it)) {
      const n = out[0], i = out[1], k = n.k[i], v = n.v !== null ? n.v[i] : undefined;
      if (dk && dv) {
        try { dk(k, v); } catch (e) {
          try { dv(v, k); } catch (e2) { globalThis.__rt.js_abort("panic in a destructor during cleanup"); }
          throw e;
        }
        dv(v, k);
      } else if (dk) dk(k, v);
      else dv(v, k);
    }
  };
  try { drain(); } catch (e) {
    try { drain(); } catch (e2) { globalThis.__rt.js_abort("panic in a destructor during cleanup"); }
    throw e;
  }
};

globalThis.__rt.bt_clone = (m, ck, cv) => {
  const go = !ck && !cv
    ? (n) => {
        const c = n.c !== null ? [] : null;
        if (c !== null) { for (let i = 0; i < n.c.length; i++) c.push(go(n.c[i])); }
        return { k: n.k.slice(), v: n.v === null ? null : n.v.slice(), c: c };
      }
    : (n) => {
        const len = n.k.length, k = [], v = n.v === null ? null : [];
        const c = n.c !== null ? [] : null;
        for (let i = 0; i < len; i++) {
          if (c !== null) c.push(go(n.c[i]));
          k.push(ck ? ck(n.k[i]) : n.k[i]);
          if (v !== null) v.push(cv ? cv(n.v[i]) : n.v[i]);
        }
        if (c !== null) c.push(go(n.c[len]));
        return { k: k, v: v, c: c };
      };
  return { r: go(m.r), size: m.size };
};

globalThis.__rt.bt_clear = (m, dk, dv) => {
  const root = m.r, sz = m.size;
  m.r = { k: [], v: root.v === null ? null : [], c: null };
  m.size = 0;
  if (sz === 0 || (!dk && !dv)) return;
  globalThis.__rt.bt_iter_drop(globalThis.__rt.bt_iter({ r: root, size: sz }), dk, dv);
};




