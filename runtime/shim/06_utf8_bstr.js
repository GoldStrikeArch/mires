// UTF-8 codecs and byte-string helpers. The codec wrappers construct native
// `TextEncoder` / `TextDecoder` on first use (with pure-JS fallbacks), so
// importing a package never requires codecs until non-ASCII text crosses the
// host boundary.
globalThis.__rt._encoder = {
  value: null,
  encode(value) {
    if (typeof TextEncoder === "function") {
      return (this.value || (this.value = new TextEncoder())).encode(value);
    }
    const buf = new Uint8Array(3 * value.length);
    const len = this.into(value, buf);
    return buf.subarray(0, len);
  },
  // encodeInto: the bytes written into `target`, which the caller sized to hold
  // all of them (three bytes per UTF-16 code unit is always enough). An engine
  // whose encoder predates `encodeInto` encodes and copies.
  into(value, target) {
    if (typeof TextEncoder === "function") {
      const encoder = this.value || (this.value = new TextEncoder());
      if (typeof encoder.encodeInto === "function") return encoder.encodeInto(value, target).written;
      const bytes = encoder.encode(value);
      target.set(bytes);
      return bytes.length;
    }
    let out = 0;
    const n = value.length;
    for (let i = 0; i < n; i++) {
      const c = value.charCodeAt(i);
      if (c < 0x80) {
        target[out++] = c;
      } else if (c < 0x800) {
        target[out++] = 0xc0 | (c >> 6);
        target[out++] = 0x80 | (c & 0x3f);
      } else if ((c & 0xfc00) === 0xd800 && i + 1 < n && (value.charCodeAt(i + 1) & 0xfc00) === 0xdc00) {
        const cp = 0x10000 + (((c & 0x3ff) << 10) | (value.charCodeAt(++i) & 0x3ff));
        target[out++] = 0xf0 | (cp >> 18);
        target[out++] = 0x80 | ((cp >> 12) & 0x3f);
        target[out++] = 0x80 | ((cp >> 6) & 0x3f);
        target[out++] = 0x80 | (cp & 0x3f);
      } else if ((c & 0xf800) === 0xd800) {
        target[out++] = 0xef;
        target[out++] = 0xbf;
        target[out++] = 0xbd;
      } else {
        target[out++] = 0xe0 | (c >> 12);
        target[out++] = 0x80 | ((c >> 6) & 0x3f);
        target[out++] = 0x80 | (c & 0x3f);
      }
    }
    return out;
  },
};
globalThis.__rt._decoder = {
  value: null,
  decode(value) {
    if (typeof TextDecoder === "function") {
      return (this.value || (this.value = new TextDecoder("utf-8", { ignoreBOM: true }))).decode(value);
    }
    let out = "";
    const codes = [];
    for (let i = 0, n = value.length; i < n;) {
      const b0 = value[i++];
      if (b0 < 0x80) {
        codes.push(b0);
      } else {
        let cp = 0xfffd;
        const b1 = i < n ? value[i] : -1;
        if (b0 >= 0xc2 && b0 <= 0xdf && (b1 & 0xc0) === 0x80) {
          i++;
          cp = ((b0 & 0x1f) << 6) | (b1 & 0x3f);
        } else if (
          b0 >= 0xe0 && b0 <= 0xef &&
          b1 >= (b0 === 0xe0 ? 0xa0 : 0x80) && b1 <= (b0 === 0xed ? 0x9f : 0xbf)
        ) {
          i++;
          const b2 = i < n ? value[i] : -1;
          if ((b2 & 0xc0) === 0x80) {
            i++;
            cp = ((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f);
          }
        } else if (
          b0 >= 0xf0 && b0 <= 0xf4 &&
          b1 >= (b0 === 0xf0 ? 0x90 : 0x80) && b1 <= (b0 === 0xf4 ? 0x8f : 0xbf)
        ) {
          i++;
          const b2 = i < n ? value[i] : -1;
          if ((b2 & 0xc0) === 0x80) {
            i++;
            const b3 = i < n ? value[i] : -1;
            if ((b3 & 0xc0) === 0x80) {
              i++;
              cp = (((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f)) - 0x10000;
              codes.push(0xd800 | (cp >> 10));
              cp = 0xdc00 | (cp & 0x3ff);
            }
          }
        }
        codes.push(cp);
      }
      if (codes.length >= 4096) {
        out += String.fromCharCode.apply(null, codes);
        codes.length = 0;
      }
    }
    if (codes.length > 0) out += String.fromCharCode.apply(null, codes);
    return out;
  },
};

globalThis.__rt._str_memo_bufs = null;
globalThis.__rt._str_memo_tag = Symbol("mires.str_memo");

// detach_str_memo(p): when a `*const str` backed by a memoized `&str` byte view
// (`bstr_bytes`, `bstr_bytes_const`, `bstr_utf8_bytes`) crosses a const->mut
// boundary (`*const str as *mut str`, `&mut *p_const`, `NonNull::from(&str).as_mut()`),
// detach a fresh copy so writes cannot corrupt `_bstr_memo` for unrelated uses
// of the same string. Live heap blocks (`Box<str>`, `String`), stack arrays, and
// already-detached buffers are never in `_str_memo_bufs` and pass through unchanged.
globalThis.__rt.detach_str_memo = (p) => {
  if (
    typeof p === "object" &&
    p !== null &&
    p.$b != null &&
    ((globalThis.__rt._str_memo_bufs !== null && globalThis.__rt._str_memo_bufs.has(p.$b)) ||
      p.$b[globalThis.__rt._str_memo_tag] === true)
  ) {
    return {
      $b: p.$b.slice(p.$o, p.$o + p.$l),
      $o: 0,
      $l: p.$l,
    };
  }
  return p;
};

// ---------------------------------------------------------------------------
// Byte strings (Rust `str` representation)
// ---------------------------------------------------------------------------
//
// A Rust `str` is a *byte string*: a JavaScript string whose code unit `i` is
// byte `i` of the UTF-8 text, so every unit is below 256, `length` is the Rust
// byte length, and a byte offset is an index. Only two helpers are UTF-8 codecs
// (`bstr_in` / `bstr_out`, plus the fat-slice `bstr_utf8_bytes` / `fstr_out`),
// and they run where Rust text meets the host. Every other conversion is a copy
// of code units.

// _bstr_units(buf, off, len): the byte string of `len` bytes at `buf[off]`, a
// plain array or a typed array. An `i8` element is read as its byte.
// `String.fromCharCode` takes a bounded run of arguments, so long runs chunk.
globalThis.__rt._bstr_units = (buf, off, len) => {
  if (len <= 0) return "";
  if (buf instanceof Uint8Array) {
    if (len <= 16) return _bstr_u8_16(buf, off, len);
    if (len <= 32) {
      return _bstr_u8_16(buf, off, 16) + _bstr_u8_16(buf, off + 16, len - 16);
    }
    if (_bstr_u8_to_latin1 !== null) {
      return _bstr_u8_to_latin1(buf, off, len);
    }
    let out = "";
    for (let at = 0; at < len; at += 4096) {
      const end = Math.min(len, at + 4096);
      out += String.fromCharCode.apply(null, buf.subarray(off + at, off + end));
    }
    return out;
  }
  if (len === 1) return String.fromCharCode(buf[off] & 0xff);
  if (len === 2) return String.fromCharCode(buf[off] & 0xff, buf[off + 1] & 0xff);
  if (len === 3) {
    return String.fromCharCode(buf[off] & 0xff, buf[off + 1] & 0xff, buf[off + 2] & 0xff);
  }
  if (len === 4) {
    return String.fromCharCode(
      buf[off] & 0xff,
      buf[off + 1] & 0xff,
      buf[off + 2] & 0xff,
      buf[off + 3] & 0xff,
    );
  }
  if (len <= 16) {
    for (let i = 0; i < len; i++) _bstr_u_buf[i] = buf[off + i] & 0xff;
    return _bstr_u8_16(_bstr_u_buf, 0, len);
  }
  if (len <= 32) {
    for (let i = 0; i < len; i++) _bstr_u_buf[i] = buf[off + i] & 0xff;
    return _bstr_u8_16(_bstr_u_buf, 0, 16) + _bstr_u8_16(_bstr_u_buf, 16, len - 16);
  }
  if (_bstr_u_chunk === null) {
    _bstr_u_chunk = new Uint8Array(4096);
    if (_bstr_u8_to_latin1 !== null) {
      _bstr_u_chunk_b = Buffer.from(_bstr_u_chunk.buffer, 0, 4096);
    }
  }
  const chunk = _bstr_u_chunk;
  if (len <= 4096) {
    for (let i = 0; i < len; i++) chunk[i] = buf[off + i];
    return _bstr_u_chunk_b !== null
      ? _bstr_u_chunk_b.toString("latin1", 0, len)
      : String.fromCharCode.apply(null, chunk.subarray(0, len));
  }
  let out = "";
  for (let at = 0; at < len; at += 4096) {
    const n = len - at < 4096 ? len - at : 4096;
    for (let i = 0; i < n; i++) chunk[i] = buf[off + at + i];
    out += _bstr_u_chunk_b !== null
      ? _bstr_u_chunk_b.toString("latin1", 0, n)
      : String.fromCharCode.apply(null, chunk.subarray(0, n));
  }
  return out;
};
function _bstr_u8_16(b, o, n) {
  switch (n) {
    case 1: return String.fromCharCode(b[o]);
    case 2: return String.fromCharCode(b[o], b[o + 1]);
    case 3: return String.fromCharCode(b[o], b[o + 1], b[o + 2]);
    case 4: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);
    case 5: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4]);
    case 6: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5]);
    case 7: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6]);
    case 8: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]);
    case 9: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7], b[o + 8]);
    case 10: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7], b[o + 8], b[o + 9]);
    case 11: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7], b[o + 8], b[o + 9], b[o + 10]);
    case 12: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7], b[o + 8], b[o + 9], b[o + 10], b[o + 11]);
    case 13: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7], b[o + 8], b[o + 9], b[o + 10], b[o + 11], b[o + 12]);
    case 14: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7], b[o + 8], b[o + 9], b[o + 10], b[o + 11], b[o + 12], b[o + 13]);
    case 15: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7], b[o + 8], b[o + 9], b[o + 10], b[o + 11], b[o + 12], b[o + 13], b[o + 14]);
    default: return String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7], b[o + 8], b[o + 9], b[o + 10], b[o + 11], b[o + 12], b[o + 13], b[o + 14], b[o + 15]);
  }
}
const _bstr_u_buf = new Uint8Array(32);
let _bstr_u_chunk = null;
let _bstr_u_chunk_b = null;
const _bstr_u8_to_latin1 =
  typeof Buffer === "function" && typeof Buffer.from === "function"
    ? (buf, off, len) => Buffer.from(buf.buffer, buf.byteOffset + off, len).toString("latin1")
    : null;

// bstr_in(s): host text as the byte string of its UTF-8 bytes -- exactly the
// bytes `TextEncoder` writes, so a lone surrogate is U+FFFD (EF BF BD). ASCII
// text is its own byte string and comes back as is.
globalThis.__rt.bstr_in = (s) => {
  if (globalThis.__rt._bstr_is_ascii(s)) return s;
  if (s.length > 32 && _bstr_utf8_to_latin1 !== null) {
    return _bstr_utf8_to_latin1(s);
  }
  const bytes = globalThis.__rt._encoder.encode(s);
  return globalThis.__rt._bstr_units(bytes, 0, bytes.length);
};
const _bstr_utf8_to_latin1 =
  typeof Buffer === "function" && typeof Buffer.from === "function"
    ? (s) => Buffer.from(s, "utf8").toString("latin1")
    : null;

// _bstr_is_ascii(s): fast non-RegExp ASCII predicate. Short/medium strings
// (`< 128` code units) and `Buffer`-free environments use a 4x-unrolled
// `charCodeAt` bitwise-OR loop that V8 TurboFan inlines directly into callers
// without RegExp or Node C++ FFI stub overhead; longer strings (`>= 128`) use
// `Buffer.byteLength(s) === s.length` when `Buffer` is available (exact for all
// UTF-16 including lone surrogates).
globalThis.__rt._bstr_is_ascii = (s) => {
  const n = s.length;
  if (n >= 128 && _bstr_is_ascii_buf !== null) return _bstr_is_ascii_buf(s);
  let i = 0;
  for (; i + 3 < n; i += 4) {
    if (
      (s.charCodeAt(i) |
        s.charCodeAt(i + 1) |
        s.charCodeAt(i + 2) |
        s.charCodeAt(i + 3)) >
      127
    ) {
      return false;
    }
  }
  for (; i < n; i++) {
    if (s.charCodeAt(i) > 127) return false;
  }
  return true;
};
const _bstr_is_ascii_buf =
  typeof Buffer === "function" && typeof Buffer.byteLength === "function"
    ? (s) => Buffer.byteLength(s) === s.length
    : null;

// Single-pass 4x-unrolled ASCII case conversion for UTF-8 byte strings (`bstr`):
// - Short already-lowercase (or already-uppercase) ASCII returns `s` directly
//   with zero allocation.
// - Short ASCII strings containing convertible letters finish the ASCII check and
//   delegate to native `s.toLowerCase()` / `s.toUpperCase()`.
// - Long strings (`>= 128`) use `Buffer.byteLength` SIMD ASCII check when
//   available (faster than a JS `charCodeAt` loop + `toLowerCase()`).
// - Any non-ASCII byte (`> 127`) bails out immediately to `bstr_out` -> Unicode
//   case fold -> `bstr_in`.
globalThis.__rt.bstr_to_lowercase = (s) => {
  const n = s.length;
  if (n === 0) return "";
  if (n >= 128 && _bstr_is_ascii_buf !== null) {
    return _bstr_is_ascii_buf(s)
      ? s.toLowerCase()
      : globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toLowerCase());
  }
  let hi = 0;
  let i = 0;
  for (; i + 3 < n; i += 4) {
    const c0 = s.charCodeAt(i);
    const c1 = s.charCodeAt(i + 1);
    const c2 = s.charCodeAt(i + 2);
    const c3 = s.charCodeAt(i + 3);
    hi |= c0 | c1 | c2 | c3;
    if (hi > 127) return globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toLowerCase());
    if (
      ((c0 - 65) >>> 0) < 26 ||
      ((c1 - 65) >>> 0) < 26 ||
      ((c2 - 65) >>> 0) < 26 ||
      ((c3 - 65) >>> 0) < 26
    ) {
      i += 4;
      for (; i + 3 < n; i += 4) {
        if (
          (s.charCodeAt(i) |
            s.charCodeAt(i + 1) |
            s.charCodeAt(i + 2) |
            s.charCodeAt(i + 3)) >
          127
        ) {
          return globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toLowerCase());
        }
      }
      for (; i < n; i++) {
        if (s.charCodeAt(i) > 127) {
          return globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toLowerCase());
        }
      }
      return s.toLowerCase();
    }
  }
  for (; i < n; i++) {
    const c = s.charCodeAt(i);
    hi |= c;
    if (((c - 65) >>> 0) < 26) {
      i++;
      for (; i < n; i++) hi |= s.charCodeAt(i);
      return hi > 127
        ? globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toLowerCase())
        : s.toLowerCase();
    }
  }
  return hi > 127
    ? globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toLowerCase())
    : s;
};

globalThis.__rt.bstr_to_uppercase = (s) => {
  const n = s.length;
  if (n === 0) return "";
  if (n >= 128 && _bstr_is_ascii_buf !== null) {
    return _bstr_is_ascii_buf(s)
      ? s.toUpperCase()
      : globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toUpperCase());
  }
  let hi = 0;
  let i = 0;
  for (; i + 3 < n; i += 4) {
    const c0 = s.charCodeAt(i);
    const c1 = s.charCodeAt(i + 1);
    const c2 = s.charCodeAt(i + 2);
    const c3 = s.charCodeAt(i + 3);
    hi |= c0 | c1 | c2 | c3;
    if (hi > 127) return globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toUpperCase());
    if (
      ((c0 - 97) >>> 0) < 26 ||
      ((c1 - 97) >>> 0) < 26 ||
      ((c2 - 97) >>> 0) < 26 ||
      ((c3 - 97) >>> 0) < 26
    ) {
      i += 4;
      for (; i + 3 < n; i += 4) {
        if (
          (s.charCodeAt(i) |
            s.charCodeAt(i + 1) |
            s.charCodeAt(i + 2) |
            s.charCodeAt(i + 3)) >
          127
        ) {
          return globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toUpperCase());
        }
      }
      for (; i < n; i++) {
        if (s.charCodeAt(i) > 127) {
          return globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toUpperCase());
        }
      }
      return s.toUpperCase();
    }
  }
  for (; i < n; i++) {
    const c = s.charCodeAt(i);
    hi |= c;
    if (((c - 97) >>> 0) < 26) {
      i++;
      for (; i < n; i++) hi |= s.charCodeAt(i);
      return hi > 127
        ? globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toUpperCase())
        : s.toUpperCase();
    }
  }
  return hi > 127
    ? globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toUpperCase())
    : s;
};

globalThis.__rt._bstr_is_ascii_range = (s, off, len) => {
  if (len === 0) return true;
  if (off === 0 && len === s.length) return globalThis.__rt._bstr_is_ascii(s);
  if (len >= 128 && _bstr_is_ascii_buf !== null) {
    return _bstr_is_ascii_buf(s.slice(off, off + len));
  }
  let i = off;
  const end = off + len;
  for (; i + 3 < end; i += 4) {
    if (
      (s.charCodeAt(i) |
        s.charCodeAt(i + 1) |
        s.charCodeAt(i + 2) |
        s.charCodeAt(i + 3)) >
      127
    ) {
      return false;
    }
  }
  for (; i < end; i++) {
    if (s.charCodeAt(i) > 127) return false;
  }
  return true;
};

globalThis.__rt.bstr_cmp_range = (a, ao, b, bo, n) => {
  for (let i = 0; i < n; i++) {
    const d = a.charCodeAt(ao + i) - b.charCodeAt(bo + i);
    if (d !== 0) return d;
  }
  return 0;
};

globalThis.__rt.bstr_eq_arr = (s, so, arr, n) => {
  for (let i = 0; i < n; i++) {
    if (s.charCodeAt(so + i) !== arr[i]) return false;
  }
  return true;
};

globalThis.__rt.bstr_cmp_ptr = (s, so, p, n) => {
  if (n === 0) return 0;
  if (typeof p === "object" && p !== null && p.$s === undefined) {
    const pb = p.$b, po = p.$o;
    if (typeof po === "number" && typeof pb === "object" && pb !== null
        && po >= 0 && po + n <= pb.length
        && (!_has_views || pb[globalThis.__rt._view_sym] === undefined)) {
      if (pb instanceof Uint8Array) {
        const blk = globalThis.__rt._blk_get(pb);
        if (blk === undefined
            ? ((!_has_freed_ta || pb[globalThis.__rt._freed] !== true) && (!_has_retyped || pb[globalThis.__rt._retyped] !== true))
            : (blk.es === 1 && (blk.typed === undefined || blk.typed === pb))) {
          for (let i = 0; i < n; i++) {
            const d = s.charCodeAt(so + i) - pb[po + i];
            if (d !== 0) return d;
          }
          return 0;
        }
      } else if (Array.isArray(pb)) {
        const blk = globalThis.__rt._blk_get(pb);
        if (blk === undefined || (blk.es === 1 && blk.typed === undefined)) {
          for (let i = 0; i < n; i++) {
            const d = s.charCodeAt(so + i) - pb[po + i];
            if (d !== 0) return d;
          }
          return 0;
        }
      }
    }
  }
  const bv = globalThis.__rt.bstr_bytes(s);
  return globalThis.__rt.compare_bytes({ $b: bv.$b, $o: bv.$o + so }, p, n);
};

globalThis.__rt.ptr_cmp_bstr = (p, s, so, n) => {
  const r = globalThis.__rt.bstr_cmp_ptr(s, so, p, n);
  return r === 0 ? 0 : -r;
};

globalThis.__rt.bstr_copy_to = (s, so, dst, n) => {
  if (n === 0) return;
  if (typeof dst === "object" && dst !== null && dst.$s === undefined) {
    const db = dst.$b, doff = dst.$o;
    if (typeof doff === "number" && typeof db === "object" && db !== null
        && doff >= 0 && doff + n <= db.length
        && (!_has_views || db[globalThis.__rt._view_sym] === undefined)) {
      if (db instanceof Uint8Array) {
        const blk = globalThis.__rt._blk_get(db);
        if (blk === undefined
            ? ((!_has_freed_ta || db[globalThis.__rt._freed] !== true) && (!_has_retyped || db[globalThis.__rt._retyped] !== true))
            : (blk.es === 1 && (blk.typed === undefined || blk.typed === db))) {
          if (blk !== undefined && blk.fresh) blk.fresh = false;
          for (let i = 0; i < n; i++) db[doff + i] = s.charCodeAt(so + i);
          return;
        }
      } else if (Array.isArray(db) && !(_has_boxed && db.length === 1 && globalThis.__rt._boxed.has(db))) {
        const blk = globalThis.__rt._blk_get(db);
        if (blk === undefined || (blk.es === 1 && blk.typed === undefined)) {
          if (blk !== undefined && blk.fresh) blk.fresh = false;
          for (let i = 0; i < n; i++) db[doff + i] = s.charCodeAt(so + i);
          return;
        }
      }
    }
  }
  const bv = globalThis.__rt.bstr_bytes(s);
  globalThis.__rt.copy_nonoverlapping(dst, { $b: bv.$b, $o: bv.$o + so }, n);
};

globalThis.__rt.bytes_is_ascii = (s) => {
  const buf = s.$b;
  if (typeof buf === "string") {
    for (let i = s.$o, end = s.$o + s.$l; i < end; i++) if (buf.charCodeAt(i) >= 128) return false;
    return true;
  }
  for (let i = s.$o, end = s.$o + s.$l; i < end; i++) if (!(buf[i] < 128)) return false;
  return true;
};

// bstr_out(s): a byte string as the host text it encodes. A byte string is
// always well-formed UTF-8 (Rust's invariant), so ASCII text comes back as is;
// non-ASCII strings <= 48 bytes decode in pure JS (zero Uint8Array /
// TextDecoder C++ call), 49..=1024 reuse a shared scratch Uint8Array, and larger
// strings allocate a fresh Uint8Array. Small/medium strings (1..=256 bytes) hit
// a 256-slot direct-mapped cache without retaining large buffers.
globalThis.__rt.bstr_out = (s) => {
  const n = s.length;
  if (n === 0) return "";
  let h = 0;
  if (n <= 256) {
    h = (n ^ (s.charCodeAt(0) * 31) ^ (s.charCodeAt(n >> 1) * 17) ^ (s.charCodeAt(n - 1) * 7)) & 255;
    if (_bout_k[h] === s) return _bout_v[h];
  }
  if (globalThis.__rt._bstr_is_ascii(s)) {
    if (n <= 256) {
      _bout_k[h] = s;
      _bout_v[h] = s;
    }
    return s;
  }
  let out;
  if (n <= 48) {
    out = "";
    let i = 0;
    while (i < n) {
      const start = i;
      while (i < n && s.charCodeAt(i) < 0x80) i++;
      if (i > start) out += s.slice(start, i);
      if (i >= n) break;
      const b0 = s.charCodeAt(i);
      if (b0 < 0xe0) {
        out += String.fromCharCode(((b0 & 0x1f) << 6) | (s.charCodeAt(i + 1) & 0x3f));
        i += 2;
      } else if (b0 < 0xf0) {
        out += String.fromCharCode(
          ((b0 & 0x0f) << 12) | ((s.charCodeAt(i + 1) & 0x3f) << 6) | (s.charCodeAt(i + 2) & 0x3f),
        );
        i += 3;
      } else {
        const cp =
          (((b0 & 0x07) << 18) |
            ((s.charCodeAt(i + 1) & 0x3f) << 12) |
            ((s.charCodeAt(i + 2) & 0x3f) << 6) |
            (s.charCodeAt(i + 3) & 0x3f)) -
          0x10000;
        out += String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
        i += 4;
      }
    }
  } else if (_bstr_latin1_to_utf8 !== null) {
    out = _bstr_latin1_to_utf8(s);
  } else {
    const bytes =
      n <= 1024
        ? (_bstr_out_buf || (_bstr_out_buf = new Uint8Array(1024))).subarray(0, n)
        : new Uint8Array(n);
    for (let j = 0; j < n; j++) bytes[j] = s.charCodeAt(j);
    out = globalThis.__rt._decoder.decode(bytes);
  }
  if (n <= 256) {
    _bout_k[h] = s;
    _bout_v[h] = out;
  }
  return out;
};
const _bstr_latin1_to_utf8 =
  typeof Buffer === "function" && typeof Buffer.from === "function"
    ? (s) => Buffer.from(s, "latin1").toString("utf8")
    : null;
let _bstr_out_buf;
const _bout_k = new Array(256).fill("");
const _bout_v = new Array(256).fill("");

// bstr_char(point): the byte string of one Rust `char`, its UTF-8 bytes.
globalThis.__rt.bstr_char = (c) => {
  if (c < 0x80) return String.fromCharCode(c);
  if (c < 0x800) return String.fromCharCode(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
  if (c < 0x10000) {
    return String.fromCharCode(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
  }
  return String.fromCharCode(
    0xf0 | (c >> 18),
    0x80 | ((c >> 12) & 0x3f),
    0x80 | ((c >> 6) & 0x3f),
    0x80 | (c & 0x3f),
  );
};

// `_bstr_src_tbl` owns the reverse `Uint8Array -> string` cache separately from
// `_bstr_memo` so `bstr_bytes_const` can register static views without pulling
// `_bstr_memo`, and `_has_bstr_of` lets dead-branch pruning strip registration
// whenever `bstr_of` is unreachable. Long (`> 64B`) and static views register
// in `_bstr_src` (`WeakMap`) so large-document subslices survive across turns,
// while short (`<= 64B`) `bstr_bytes` views use the 8-slot `_bsrc_rk`/`_bsrc_rv`
// ring to avoid per-string `WeakMap.set` C++ calls and GC ephemeron pressure.
globalThis.__rt._bstr_src_tbl = null;
let _bstr_src;
let _bsrc_k;
let _bsrc_v;
let _bsrc_miss;
let _bsrc_rk;
let _bsrc_rv;
let _bsrc_ri = 0;
let _bsrc_dirty = false;
let _has_bstr_of = false;
const _bstr_empty = { $b: new Uint8Array(0), $o: 0, $l: 0 };

// The byte-view memo of `bstr_bytes`: holds at most 4 MiB of byte views (plus
// up to two huge strings > budget / 4) and clears on microtask unwind. A view's
// buffer is the string's code units, so `_bstr_src` maps every memoized buffer
// back to its string and `bstr_of` over any range of it is a `slice`; the
// `_bsub_*` cache maps such a slice back to its view, so asking for the bytes
// of a slice just made copies nothing.
globalThis.__rt._bstr_memo = { map: new Map(), utf8: new Map(), bytes: 0, huge: [], armed: false, budget: 4194304 };
let _bsub_arm;
let _bsub_clear;
function _arm_bstr_memo() {
  const memo = globalThis.__rt._bstr_memo;
  if (!memo.armed) {
    memo.armed = true;
    if (typeof queueMicrotask === "function") queueMicrotask(globalThis.__rt._bstr_memo_clear);
  }
}
function _bstr_memo_put(map, key, record, n) {
  const memo = globalThis.__rt._bstr_memo;
  if (!memo.armed) {
    if (_bsub_arm === undefined) _bsub_arm = _arm_bstr_memo;
    _arm_bstr_memo();
  }
  if (n > memo.budget / 4) {
    if (memo.huge.length === 2) {
      const evicted = memo.huge.shift();
      evicted.map.delete(evicted.key);
      if (_bsub_clear !== undefined) _bsub_clear();
    }
    memo.huge.push({ map, key });
  } else {
    if (memo.bytes + n > memo.budget) {
      const kept = memo.huge.map((e) => ({ map: e.map, key: e.key, val: e.map.get(e.key) }));
      memo.map.clear();
      memo.utf8.clear();
      for (let i = 0; i < kept.length; i++) kept[i].map.set(kept[i].key, kept[i].val);
      memo.bytes = 0;
      if (_bsub_clear !== undefined) _bsub_clear();
    }
    memo.bytes += n;
  }
  map.set(key, record);
}

globalThis.__rt._bstr_memo_clear = () => {
  const memo = globalThis.__rt._bstr_memo;
  memo.map.clear();
  memo.utf8.clear();
  memo.bytes = 0;
  memo.huge.length = 0;
  memo.armed = false;
  if (_has_bstr_of) {
    _bsrc_k = _bsrc_v = _bsrc_miss = undefined;
    if (_bsrc_dirty) {
      _bsrc_rk.fill(undefined);
      _bsrc_rv.fill(undefined);
      _bsrc_ri = 0;
      _bsrc_dirty = false;
    }
  }
  if (_bsub_clear !== undefined) _bsub_clear();
};

// _bstr_sub_reset / _bsub_* / _bshort_*: isolate the 6-entry long (2-slot MRU
// parent cache + 4-slot child ring) and 256-slot direct-mapped short-string
// caches outside `_bstr_memo` so bundles using only `bstr_utf8_bytes` tree-shake them.
globalThis.__rt._bstr_sub_reset = () => {
  _bsub_k0 = _bsub_k1 = _bsub_k2 = _bsub_k3 = _bsub_k4 = _bsub_k5 = _bsub_miss0 = _bsub_miss1 = "";
  _bsub_v0 = _bsub_v1 = _bsub_v2 = _bsub_v3 = _bsub_v4 = _bsub_v5 = undefined;
  _bsub_i = 0;
  if (_bshort_dirty) {
    _bshort_k.fill("");
    _bshort_v.fill(undefined);
    _bshort_dirty = false;
  }
  if (globalThis.__rt._bstr_memo.map.size === 0) {
    _bsub_max_len = 0;
    globalThis.__rt._bsub_prop = null;
  }
};
let _bsub_k0 = "";
let _bsub_v0;
let _bsub_k1 = "";
let _bsub_v1;
let _bsub_k2 = "";
let _bsub_v2;
let _bsub_k3 = "";
let _bsub_v3;
let _bsub_k4 = "";
let _bsub_v4;
let _bsub_k5 = "";
let _bsub_v5;
let _bsub_miss0 = "";
let _bsub_miss1 = "";
let _bsub_max_len = 0;
let _bsub_i = 0;
const _bshort_k = new Array(256).fill("");
const _bshort_v = new Array(256).fill(undefined);
let _bshort_dirty = false;
function _bshort_put(k, v) {
  const n = k.length;
  if (n === 0) return;
  const h = (n ^ (k.charCodeAt(0) * 31) ^ (k.charCodeAt(n >> 1) * 17) ^ (k.charCodeAt(n - 1) * 7)) & 255;
  _bshort_k[h] = k;
  _bshort_v[h] = v;
  _bshort_dirty = true;
}
function _bsub_ring(k, v) {
  if (_bsub_i === 0) { _bsub_k2 = k; _bsub_v2 = v; }
  else if (_bsub_i === 1) { _bsub_k3 = k; _bsub_v3 = v; }
  else if (_bsub_i === 2) { _bsub_k4 = k; _bsub_v4 = v; }
  else { _bsub_k5 = k; _bsub_v5 = v; }
  _bsub_i = (_bsub_i + 1) & 3;
}
function _bsub_promote(k, v) {
  if (_bsub_k1 !== "") _bsub_ring(_bsub_k1, _bsub_v1);
  if (_bsub_k0 !== "") { _bsub_k1 = _bsub_k0; _bsub_v1 = _bsub_v0; }
  _bsub_k0 = k; _bsub_v0 = v;
}
function _bsub_set(k, v, child) {
  if (_bsub_miss0.length === k.length) _bsub_miss0 = "";
  if (_bsub_miss1.length === k.length) _bsub_miss1 = "";
  if (_bsub_k0 === "" || k.length > _bsub_k0.length || (!child && k.length >= (_bsub_k0.length >>> 2))) {
    _bsub_promote(k, v);
    return;
  }
  if (!child) {
    if (_bsub_k1 !== "") _bsub_ring(_bsub_k1, _bsub_v1);
    _bsub_k1 = k; _bsub_v1 = v;
    return;
  }
  _bsub_ring(k, v);
}
// Match existing slots by O(1) immutable-view provenance ($b, $o, $l) rather than
// string `===`, because `k` is a fresh SlicedString whose `===` against an equal-length
// cached slice performs an O(N) byte-by-byte memcmp.
function _bsub_put(k, b, o, l, child) {
  if (_bsub_v0 !== undefined) {
    if (_bsub_v0.$o === o && _bsub_v0.$l === l && _bsub_v0.$b === b) { _bsub_k0 = k; return; }
    if (_bsub_v1 !== undefined && _bsub_v1.$o === o && _bsub_v1.$l === l && _bsub_v1.$b === b) { _bsub_k1 = k; return; }
    if (_bsub_v2 !== undefined && _bsub_v2.$o === o && _bsub_v2.$l === l && _bsub_v2.$b === b) { _bsub_k2 = k; return; }
    if (_bsub_v3 !== undefined && _bsub_v3.$o === o && _bsub_v3.$l === l && _bsub_v3.$b === b) { _bsub_k3 = k; return; }
    if (_bsub_v4 !== undefined && _bsub_v4.$o === o && _bsub_v4.$l === l && _bsub_v4.$b === b) { _bsub_k4 = k; return; }
    if (_bsub_v5 !== undefined && _bsub_v5.$o === o && _bsub_v5.$l === l && _bsub_v5.$b === b) { _bsub_k5 = k; return; }
  }
  _bsub_set(k, { $b: b, $o: o, $l: l }, child);
}

// bstr_bytes(s): `str::as_bytes` of a byte string, `{ $b, $o, $l }` over a
// `Uint8Array` of its code units, memoized for the operation.
//
// Empty strings share `_bstr_empty`; short strings (`1..=64` bytes) hit the
// dedicated 256-slot direct-mapped `_bshort_*` cache (populated by `bstr_bytes`,
// `bstr_of`, and `_bstr_sub_propagate`) without evicting longer parent slices
// in `_bsub_*`.
globalThis.__rt.bstr_bytes = (s) => {
  const n = s.length;
  if (n === 0) return _bstr_empty;
  if (n > 64) return _bstr_bytes_long(s, n);
  const h = (n ^ (s.charCodeAt(0) * 31) ^ (s.charCodeAt(n >> 1) * 17) ^ (s.charCodeAt(n - 1) * 7)) & 255;
  if (_bshort_k[h] === s) { _bshort_k[h] = s; return _bshort_v[h]; }
  const memo = globalThis.__rt._bstr_memo;
  let record = memo.map.size !== 0 ? memo.map.get(s) : undefined;
  if (record !== undefined) {
    _bshort_k[h] = s;
    _bshort_v[h] = record;
    _bshort_dirty = true;
    if (globalThis.__rt._bsub_prop === null) {
      _bsub_clear = globalThis.__rt._bstr_sub_reset;
      globalThis.__rt._bsub_prop = _bstr_sub_propagate;
      globalThis.__rt._bsub_of = _bstr_sub_propagate;
    }
    return record;
  }
  const bytes = new Uint8Array(n);
  for (let i = 0; i < n; i++) bytes[i] = s.charCodeAt(i);
  if (globalThis.__rt._str_memo_tag !== null) {
    (globalThis.__rt._str_memo_bufs || (globalThis.__rt._str_memo_bufs = new WeakSet())).add(bytes);
  }
  record = { $b: bytes, $o: 0, $l: n };
  if (_has_bstr_of) {
    _bsrc_k = bytes;
    _bsrc_v = s;
    _bsrc_rk[_bsrc_ri] = bytes;
    _bsrc_rv[_bsrc_ri] = s;
    _bsrc_ri = (_bsrc_ri + 1) & 7;
    _bsrc_dirty = true;
  }
  if (memo.armed && memo.bytes + n <= memo.budget && n <= (memo.budget >>> 2)) {
    memo.bytes += n;
    memo.map.set(s, record);
  } else {
    _bstr_memo_put(memo.map, s, record, n);
  }
  _bshort_k[h] = s;
  _bshort_v[h] = record;
  _bshort_dirty = true;
  if (globalThis.__rt._bsub_prop === null) {
    _bsub_clear = globalThis.__rt._bstr_sub_reset;
    globalThis.__rt._bsub_prop = _bstr_sub_propagate;
    globalThis.__rt._bsub_of = _bstr_sub_propagate;
  }
  return record;
};
function _bstr_bytes_long(s, n) {
  if (_bsub_k0 !== "") {
    if (s === _bsub_k0) { _bsub_k0 = s; return _bsub_v0; }
    if (s === _bsub_k1) { _bsub_k1 = s; return _bsub_v1; }
    if (s === _bsub_k2) { _bsub_k2 = s; return _bsub_v2; }
    if (s === _bsub_k3) { _bsub_k3 = s; return _bsub_v3; }
    if (s === _bsub_k4) { _bsub_k4 = s; return _bsub_v4; }
    if (s === _bsub_k5) { _bsub_k5 = s; return _bsub_v5; }
  }
  const memo = globalThis.__rt._bstr_memo;
  let record = n <= _bsub_max_len && s !== _bsub_miss0 && s !== _bsub_miss1 && memo.map.size !== 0 ? memo.map.get(s) : undefined;
  if (record !== undefined) {
    _bsub_set(s, record, false);
    if (globalThis.__rt._bsub_prop === null) {
      _bsub_clear = globalThis.__rt._bstr_sub_reset;
      globalThis.__rt._bsub_prop = _bstr_sub_propagate;
      globalThis.__rt._bsub_of = _bstr_sub_propagate;
    }
    return record;
  }
  let bytes;
  if (_bstr_buf_from !== null) {
    bytes = _bstr_buf_from(s);
  } else {
    bytes = new Uint8Array(n);
    for (let i = 0; i < n; i++) bytes[i] = s.charCodeAt(i);
  }
  record = { $b: bytes, $o: 0, $l: n };
  if (globalThis.__rt._str_memo_tag !== null) {
    (globalThis.__rt._str_memo_bufs || (globalThis.__rt._str_memo_bufs = new WeakSet())).add(bytes);
  }
  if (_has_bstr_of) {
    (_bstr_src || (_bstr_src = new WeakMap())).set(bytes, s);
    _bsrc_k = bytes;
    _bsrc_v = s;
  }
  _bstr_memo_put(memo.map, s, record, n);
  if (n > _bsub_max_len) _bsub_max_len = n;
  _bsub_set(s, record, false);
  if (globalThis.__rt._bsub_prop === null) {
    _bsub_clear = globalThis.__rt._bstr_sub_reset;
    globalThis.__rt._bsub_prop = _bstr_sub_propagate;
    globalThis.__rt._bsub_of = _bstr_sub_propagate;
  }
  return record;
}
const _bstr_buf_from =
  typeof Buffer === "function" && typeof Buffer.from === "function"
    ? (s) => {
        const b = Buffer.from(s, "latin1");
        return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
      }
    : null;

function _bstr_sub_propagate(s, start, sub, buf) {
  let parent_b = buf;
  let parent_o = 0;
  if (parent_b === undefined) {
    let parent;
    const sn = s.length;
    if (sn <= 64) {
      if (sn === 0 || !_bshort_dirty) return;
      const h = (sn ^ (s.charCodeAt(0) * 31) ^ (s.charCodeAt(sn >> 1) * 17) ^ (s.charCodeAt(sn - 1) * 7)) & 255;
      if (_bshort_k[h] !== s) return;
      _bshort_k[h] = s;
      parent = _bshort_v[h];
    } else {
      if (_bsub_k0 !== "") {
        if (s === _bsub_k0) { _bsub_k0 = s; parent = _bsub_v0; }
        else if (s === _bsub_k1) {
          parent = _bsub_v1;
          if (sn >= _bsub_k0.length) {
            _bsub_k1 = _bsub_k0; _bsub_v1 = _bsub_v0;
            _bsub_k0 = s; _bsub_v0 = parent;
          } else {
            _bsub_k1 = s;
          }
        } else if (s === _bsub_k2) {
          parent = _bsub_v2;
          _bsub_k2 = _bsub_k1; _bsub_v2 = _bsub_v1;
          _bsub_k1 = s; _bsub_v1 = parent;
        } else if (s === _bsub_k3) {
          parent = _bsub_v3;
          _bsub_k3 = _bsub_k1; _bsub_v3 = _bsub_v1;
          _bsub_k1 = s; _bsub_v1 = parent;
        } else if (s === _bsub_k4) {
          parent = _bsub_v4;
          _bsub_k4 = _bsub_k1; _bsub_v4 = _bsub_v1;
          _bsub_k1 = s; _bsub_v1 = parent;
        } else if (s === _bsub_k5) {
          parent = _bsub_v5;
          _bsub_k5 = _bsub_k1; _bsub_v5 = _bsub_v1;
          _bsub_k1 = s; _bsub_v1 = parent;
        }
      }
      if (parent === undefined) {
        if (sn > _bsub_max_len) return;
        if (s === _bsub_miss0) { _bsub_miss0 = s; return; }
        if (s === _bsub_miss1) { _bsub_miss1 = s; return; }
        const map = globalThis.__rt._bstr_memo.map;
        if (map.size === 0) return;
        parent = map.get(s);
        if (parent === undefined) {
          if (sn >= _bsub_miss0.length) {
            _bsub_miss1 = _bsub_miss0;
            _bsub_miss0 = s;
          } else {
            _bsub_miss1 = s;
          }
          return;
        }
        _bsub_promote(s, parent);
      }
    }
    if (parent === undefined) return;
    parent_b = parent.$b;
    parent_o = parent.$o;
  }
  if (!globalThis.__rt._bstr_memo.armed && _bsub_arm !== undefined) _bsub_arm();
  if (_bsub_clear === undefined) _bsub_clear = globalThis.__rt._bstr_sub_reset;
  const off = parent_o + start;
  const len = sub.length;
  if (len <= 64) {
    _bshort_put(sub, { $b: parent_b, $o: off, $l: len });
  } else {
    _bsub_put(sub, parent_b, off, len, true);
  }
}

// bstr_bytes_const(s): read-only static byte-string view with bounded memoization
// (registered in `_str_memo_bufs` when `detach_str_memo` is reachable so `*mut str`
// casts isolate writes without mutating the `Uint8Array` hidden class).
globalThis.__rt.bstr_bytes_const = (s) => {
  const n = s.length;
  if (n === 0) return _bstr_empty;
  if (s === _bconst_k) return _bconst_v;
  let rec = _bconst_map !== null ? _bconst_map.get(s) : undefined;
  if (rec === undefined) {
    let bytes;
    if (n >= 48 && typeof Buffer === "function" && typeof Buffer.from === "function") {
      const b = Buffer.from(s, "latin1");
      bytes = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
    } else {
      bytes = new Uint8Array(n);
      for (let i = 0; i < n; i++) bytes[i] = s.charCodeAt(i);
    }
    if (globalThis.__rt._str_memo_tag !== null) {
      (globalThis.__rt._str_memo_bufs || (globalThis.__rt._str_memo_bufs = new WeakSet())).add(bytes);
    }
    if (_has_bstr_of) {
      (_bstr_src || (_bstr_src = new WeakMap())).set(bytes, s);
      _bsrc_k = bytes;
      _bsrc_v = s;
    }
    rec = { $b: bytes, $o: 0, $l: n };
    if (_bconst_map === null) _bconst_map = new Map();
    if (_bconst_map.size < 512) _bconst_map.set(s, rec);
  }
  _bconst_k = s;
  _bconst_v = rec;
  return rec;
};
let _bconst_map = null;
let _bconst_k = "";
let _bconst_v;

// bstr_utf8_bytes(s): `{ buf, off, len }` of host UTF-16 string `s` encoded as
// UTF-8 in a single pass, fusing `bstr_bytes(bstr_in(s))`. ASCII fills a plain
// array in one charCodeAt scan; on the first non-ASCII code unit it switches to
// `TextEncoder`. Only pure-ASCII arrays are registered in `_bstr_src`, and keys
// live in `memo.utf8` so host strings never collide with Rust byte strings.
globalThis.__rt.bstr_utf8_bytes = (s) => {
  if (typeof s !== "string") {
    throw new TypeError("expected a string for str, got " + typeof s);
  }
  const n = s.length;
  if (n <= 64) {
    const bytes = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const code = s.charCodeAt(i);
      if (code > 127) {
        const enc = globalThis.__rt._encoder.encode(s);
        return { $b: enc, $o: 0, $l: enc.length };
      }
      bytes[i] = code;
    }
    return { $b: bytes, $o: 0, $l: n };
  }
  const memo = globalThis.__rt._bstr_memo;
  let record = memo.utf8.get(s);
  if (record !== undefined) return record;
  let bytes = new Uint8Array(n);
  let ascii = true;
  for (let i = 0; i < n; i++) {
    const code = s.charCodeAt(i);
    if (code > 127) {
      ascii = false;
      bytes = globalThis.__rt._encoder.encode(s);
      break;
    }
    bytes[i] = code;
  }
  record = { $b: bytes, $o: 0, $l: bytes.length };
  if (globalThis.__rt._str_memo_tag !== null) {
    (globalThis.__rt._str_memo_bufs || (globalThis.__rt._str_memo_bufs = new WeakSet())).add(bytes);
  }
  if (ascii && _has_bstr_of) {
    (_bstr_src || (_bstr_src = new WeakMap())).set(bytes, s);
    _bsrc_k = bytes;
    _bsrc_v = s;
  }
  _bstr_memo_put(memo.utf8, s, record, bytes.length);
  return record;
};

// bstr_bytes_mut(s): `as_bytes_mut`/`as_mut_ptr` -- the same bytes in a fresh,
// unmemoized record so writes never corrupt shared `_bstr_memo` views.
globalThis.__rt.bstr_bytes_mut = (s) => {
  const n = s.length;
  const bytes = new Uint8Array(n);
  for (let i = 0; i < n; i++) bytes[i] = s.charCodeAt(i);
  return { $b: bytes, $o: 0, $l: n };
};

// bstr_of(buf, off, len): `len` bytes at `buf[off]` as a byte string -- what
// `from_utf8_unchecked` and a raw `str` pointer are. No decoding: a byte is a
// code unit. A range of a memoized view is a slice of the string it came from.
globalThis.__rt.bstr_of = (() => {
  _has_bstr_of = true;
  _bsrc_rk = new Array(8);
  _bsrc_rv = new Array(8);
  return (buf, off, len) => {
    // A zero length `str` reads nothing; its buffer may not exist at all.
    if (len === 0) return "";
    if ((_bsrc_dirty || _bstr_src !== undefined) && typeof buf === "object" && buf !== null) {
      let src;
      if (buf === _bsrc_k) {
        src = _bsrc_v;
      } else if (buf !== _bsrc_miss) {
        if (_bsrc_dirty) {
          for (let i = 0; i < 8; i++) {
            if (_bsrc_rk[i] === buf) {
              src = _bsrc_rv[i];
              break;
            }
          }
        }
        if (src === undefined && _bstr_src !== undefined) {
          src = _bstr_src.get(buf);
        }
        if (src !== undefined) {
          _bsrc_k = buf;
          _bsrc_v = src;
        } else {
          _bsrc_miss = buf;
        }
      }
      if (src !== undefined && off >= 0 && len >= 0 && off + len <= src.length) {
        if (off === 0 && len === src.length) return src;
        const sub = src.slice(off, off + len);
        if (globalThis.__rt._bsub_of !== null) globalThis.__rt._bsub_of(src, off, sub, buf);
        return sub;
      }
    }
    return globalThis.__rt._bstr_units(buf, off, len);
  };
})();

// bstr_boundary(text, index): whether `index` is a char boundary of the byte
// string `text`: 0..=len, and not the index of a continuation byte.
globalThis.__rt.bstr_boundary = (text, index) =>
  Number.isInteger(index) && index >= 0 && index <= text.length &&
  (index === text.length || (text.charCodeAt(index) & 0xc0) !== 0x80);

// Set lazily by `bstr_bytes` so `bstr_get*`/`bstr_slice`/`bstr_of` do not pull `_bstr_memo`
// or `_bstr_sub_propagate` when a bundle never calls `bstr_bytes`.
globalThis.__rt._bsub_prop = null;
globalThis.__rt._bsub_of = null;

// bstr_slice(s, start, end): unchecked byte-string slice used when char-boundary
// checks are statically proven or omitted; propagates parent byte views only for
// long slices (> 64 bytes) when `_bsub_prop` is active.
globalThis.__rt.bstr_slice = (s, start, end) => {
  if (start === 0 && (end === undefined || end === s.length)) return s;
  const sub = s.slice(start, end);
  if (sub.length > 64 && globalThis.__rt._bsub_prop !== null) globalThis.__rt._bsub_prop(s, start, sub);
  return sub;
};

// bstr_get*, shared `str::get` / `&s[a..b]` slice-and-boundary helpers: return
// the substring when valid, or `undefined` otherwise.
globalThis.__rt.bstr_get = (s, start, end) => {
  const len = s.length;
  if (
    start >= 0 &&
    start <= end &&
    end <= len &&
    (start === len || (s.charCodeAt(start) & 0xc0) !== 0x80) &&
    (end === len || (s.charCodeAt(end) & 0xc0) !== 0x80)
  ) {
    if (start === 0 && end === len) return s;
    const sub = s.slice(start, end);
    if (globalThis.__rt._bsub_prop !== null && sub.length > 0) globalThis.__rt._bsub_prop(s, start, sub);
    return sub;
  }
  return undefined;
};

globalThis.__rt.bstr_get_from = (s, start) => {
  if (start === 0) return s;
  const len = s.length;
  if (start > 0 && start <= len && (start === len || (s.charCodeAt(start) & 0xc0) !== 0x80)) {
    const sub = s.slice(start);
    if (globalThis.__rt._bsub_prop !== null && sub.length > 0) globalThis.__rt._bsub_prop(s, start, sub);
    return sub;
  }
  return undefined;
};

globalThis.__rt.bstr_get_to = (s, end) => {
  const len = s.length;
  if (end === len) return s;
  if (end >= 0 && end < len && (s.charCodeAt(end) & 0xc0) !== 0x80) {
    const sub = s.slice(0, end);
    if (globalThis.__rt._bsub_prop !== null && sub.length > 0) globalThis.__rt._bsub_prop(s, 0, sub);
    return sub;
  }
  return undefined;
};

// bstr_sub*, outlined `&s[a..b]` / `&s[a..]` / `&s[..b]` helpers: preserve
// exact char-boundary checks and delegate invalid slices either to linked
// `core::str::slice_error_fail` (4 args with caller location) or to a fallback
// thunk when `loc === undefined`.
globalThis.__rt.bstr_sub = (s, start, end, fail, loc) => {
  const len = s.length;
  if (fail === undefined) {
    if (start === 0 && end === len) return s;
    const sub = s.slice(start, end);
    if (globalThis.__rt._bsub_prop !== null && sub.length > 0) globalThis.__rt._bsub_prop(s, start, sub);
    return sub;
  }
  if (
    start >= 0 &&
    start <= end &&
    end <= len &&
    (start === len || (s.charCodeAt(start) & 0xc0) !== 0x80) &&
    (end === len || (s.charCodeAt(end) & 0xc0) !== 0x80)
  ) {
    if (start === 0 && end === len) return s;
    const sub = s.slice(start, end);
    if (globalThis.__rt._bsub_prop !== null && sub.length > 0) globalThis.__rt._bsub_prop(s, start, sub);
    return sub;
  }
  return loc === undefined ? fail() : fail(s, start, end, loc);
};

globalThis.__rt.bstr_sub_from = (s, start, fail, loc) => {
  if (start === 0) return s;
  const len = s.length;
  if (start > 0 && start <= len && (start === len || (s.charCodeAt(start) & 0xc0) !== 0x80)) {
    const sub = s.slice(start);
    if (globalThis.__rt._bsub_prop !== null && sub.length > 0) globalThis.__rt._bsub_prop(s, start, sub);
    return sub;
  }
  return loc === undefined ? fail() : fail(s, start, len, loc);
};

globalThis.__rt.bstr_sub_to = (s, end, fail, loc) => {
  const len = s.length;
  if (end === len) return s;
  if (end >= 0 && end < len && (s.charCodeAt(end) & 0xc0) !== 0x80) {
    const sub = s.slice(0, end);
    if (globalThis.__rt._bsub_prop !== null && sub.length > 0) globalThis.__rt._bsub_prop(s, 0, sub);
    return sub;
  }
  return loc === undefined ? fail() : fail(s, 0, end, loc);
};

// bstr_trim_start(s), bstr_trim_end(s), bstr_trim(s): exact Rust `str::trim*`
// matching Unicode `White_Space` over a byte string.
globalThis.__rt.bstr_trim_start = (s) => s.slice(_bstr_ws_start(s));
function _bstr_ws_start(s) {
  const n = s.length;
  let i = 0;
  while (i < n) {
    const b0 = s.charCodeAt(i);
    if (b0 === 0x20 || (b0 >= 0x09 && b0 <= 0x0d)) {
      i += 1;
    } else if (b0 === 0xc2) {
      const b1 = s.charCodeAt(i + 1);
      if (b1 === 0x85 || b1 === 0xa0) i += 2;
      else break;
    } else if (b0 === 0xe1) {
      if (s.charCodeAt(i + 1) === 0x9a && s.charCodeAt(i + 2) === 0x80) i += 3;
      else break;
    } else if (b0 === 0xe2) {
      const b1 = s.charCodeAt(i + 1);
      const b2 = s.charCodeAt(i + 2);
      if (
        (b1 === 0x80 && ((b2 >= 0x80 && b2 <= 0x8a) || b2 === 0xa8 || b2 === 0xa9 || b2 === 0xaf)) ||
        (b1 === 0x81 && b2 === 0x9f)
      ) {
        i += 3;
      } else {
        break;
      }
    } else if (b0 === 0xe3) {
      if (s.charCodeAt(i + 1) === 0x80 && s.charCodeAt(i + 2) === 0x80) i += 3;
      else break;
    } else {
      break;
    }
  }
  return i;
}

globalThis.__rt.bstr_trim_end = (s) => s.slice(0, _bstr_ws_end(s, 0));
function _bstr_ws_end(s, min) {
  let j = s.length;
  while (j > min) {
    const b = s.charCodeAt(j - 1);
    if (b === 0x20 || (b >= 0x09 && b <= 0x0d)) {
      j -= 1;
    } else if ((b & 0xc0) === 0x80) {
      if (j - 2 >= min && s.charCodeAt(j - 2) === 0xc2 && (b === 0x85 || b === 0xa0)) {
        j -= 2;
      } else if (j - 3 >= min) {
        const b0 = s.charCodeAt(j - 3);
        const b1 = s.charCodeAt(j - 2);
        if (b0 === 0xe1 && b1 === 0x9a && b === 0x80) {
          j -= 3;
        } else if (
          b0 === 0xe2 &&
          ((b1 === 0x80 && ((b >= 0x80 && b <= 0x8a) || b === 0xa8 || b === 0xa9 || b === 0xaf)) ||
            (b1 === 0x81 && b === 0x9f))
        ) {
          j -= 3;
        } else if (b0 === 0xe3 && b1 === 0x80 && b === 0x80) {
          j -= 3;
        } else {
          break;
        }
      } else {
        break;
      }
    } else {
      break;
    }
  }
  return j;
}

globalThis.__rt.bstr_trim = (s) => {
  const start = _bstr_ws_start(s);
  return s.slice(start, _bstr_ws_end(s, start));
};

globalThis.__rt._bstr_out_ref = new WeakMap();
globalThis.__rt._bstr_in_ref = new WeakMap();
globalThis.__rt._bstr_unwrap_rust = new WeakMap();
globalThis.__rt._bstr_unwrap_js = new WeakMap();

globalThis.__rt._bstr_spec_key = (() => {
  const fnIds = new WeakMap();
  let nextId = 1;
  const childKey = (c) => {
    if (c === "s" || c === "u") return c;
    if (c === null) return "n";
    if (c === undefined) return "_";
    if (Array.isArray(c)) {
      let s = "f(";
      for (let i = 0; i < c.length; i++) {
        const fn = c[i];
        let id = 0;
        if (typeof fn === "function" || (typeof fn === "object" && fn !== null)) {
          id = fnIds.get(fn);
          if (id === undefined) {
            id = nextId++;
            fnIds.set(fn, id);
          }
        }
        if (i > 0) s += ",";
        s += id;
      }
      return s + ")";
    }
    return specKey(c);
  };
  const mapKey = (obj) => {
    const keys = Object.keys(obj).sort();
    let s = "{";
    for (let i = 0; i < keys.length; i++) {
      if (i > 0) s += ",";
      const k = keys[i];
      s += JSON.stringify(k) + ":" + childKey(obj[k]);
    }
    return s + "}";
  };
  const specKey = (spec) => {
    const k = spec.k;
    if (k === "o") return "o" + mapKey(spec.f);
    if (k === "e") {
      const tags = Object.keys(spec.v).sort();
      let s = "e{";
      for (let i = 0; i < tags.length; i++) {
        if (i > 0) s += ",";
        const t = tags[i];
        s += JSON.stringify(t) + ":" + mapKey(spec.v[t]);
      }
      return s + "}";
    }
    if (k === "a" || k === "slice" || k === "slot") return k + "(" + childKey(spec.c) + ")";
    return k + "(" + childKey(spec.h) + "," + childKey(spec.c) + ")";
  };
  return specKey;
})();

globalThis.__rt.bstr_str_in = (s) => {
  if (typeof s !== "string") {
    throw new TypeError(`expected a string for \`str\`, got ${typeof s}`);
  }
  return globalThis.__rt.bstr_in(s);
};

// Fat-slice `&str` (`{ $b, $o, $l }`) host-boundary conversions (when selective
// `&str` provenance analysis promotes `&str` to fat slices).
globalThis.__rt.fstr_out = (s) => {
  const len = s.$l;
  if (len === 0) return "";
  const buf = s.$b;
  const off = s.$o;
  const typed = buf instanceof Uint8Array;
  if (len <= 4096) {
    let i = 0;
    while (i < len && (buf[off + i] & 0x80) === 0) i++;
    if (i === len) {
      return String.fromCharCode.apply(
        null,
        typed
          ? buf.subarray(off, off + len)
          : off === 0 && len === buf.length && Array.isArray(buf)
            ? buf
            : Array.prototype.slice.call(buf, off, off + len),
      );
    }
  }
  let bytes;
  if (typed) {
    bytes = buf.subarray(off, off + len);
  } else {
    bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = buf[off + i];
  }
  return globalThis.__rt._decoder.decode(bytes);
};

globalThis.__rt.fstr_str_in = (s) => {
  if (typeof s !== "string") {
    throw new TypeError(`expected a string for \`str\`, got ${typeof s}`);
  }
  return globalThis.__rt.bstr_utf8_bytes(s);
};

globalThis.__rt._bstr_has = Object.prototype.hasOwnProperty;

globalThis.__rt._bstr_is_idx = (p) => {
  if (typeof p !== "string" || p.length === 0) return false;
  const c = p.charCodeAt(0);
  if (c < 48 || c > 57) return false;
  const n = p >>> 0;
  return n < 4294967295 && String(n) === p;
};

globalThis.__rt._bstr_conv = (spec, val, out, allowUndef) => {
  if (spec === "s" || spec === "u") {
    if (val === undefined && (out || allowUndef || spec === "u")) return undefined;
    return out ? globalThis.__rt.bstr_out(val) : globalThis.__rt.bstr_str_in(val);
  }
  if (val === undefined) return undefined;
  return (out ? spec[0] : spec[1])(val);
};

globalThis.__rt._bstr_wrap = (value, spec, out) => {
  if (value === null || typeof value !== "object") return value;
  const unwrap = out ? globalThis.__rt._bstr_unwrap_js : globalThis.__rt._bstr_unwrap_rust;
  if (unwrap.has(value)) return unwrap.get(value);
  const cache = out ? globalThis.__rt._bstr_out_ref : globalThis.__rt._bstr_in_ref;
  const specKey = globalThis.__rt._bstr_spec_key(spec);
  let perObj = cache.get(value);
  if (perObj !== undefined) {
    const hit = perObj.get(specKey);
    if (hit !== undefined) return hit;
  }
  const rev = out ? globalThis.__rt._bstr_unwrap_rust : globalThis.__rt._bstr_unwrap_js;
  const has = globalThis.__rt._bstr_has;
  const isIdx = globalThis.__rt._bstr_is_idx;
  const conv = globalThis.__rt._bstr_conv;
  const makeMembrane = (real, readVal, writeVal) => {
    const isArr = Array.isArray(real);
    const shadow = isArr ? [] : Object.create(Object.getPrototypeOf(real));
    const findPropDesc = (obj, prop) => {
      let cur = obj;
      while (cur !== null && cur !== undefined) {
        const d = Reflect.getOwnPropertyDescriptor(cur, prop);
        if (d !== undefined) return { owner: cur, desc: d };
        cur = Object.getPrototypeOf(cur);
      }
      return undefined;
    };
    const wrapAccDesc = (prop, desc) => {
      const outDesc = { ...desc };
      if ("get" in desc) {
        const g = desc.get;
        outDesc.get = g ? function () { return writeVal(real, prop, g.call(proxy)); } : undefined;
      }
      if ("set" in desc) {
        const s = desc.set;
        outDesc.set = s ? function (raw) { s.call(proxy, readVal(real, prop, raw)); } : undefined;
      }
      return outDesc;
    };
    const proxy = new Proxy(shadow, {
      get(st, prop, recv) {
        const stDesc = Reflect.getOwnPropertyDescriptor(st, prop);
        if (stDesc !== undefined) {
          if (!("value" in stDesc)) {
            return stDesc.get ? stDesc.get.call(recv) : undefined;
          }
          if (!stDesc.configurable && !stDesc.writable) {
            return stDesc.value;
          }
        }
        const raw = Reflect.get(real, prop, real);
        return readVal(real, prop, raw);
      },
      set(st, prop, val, recv) {
        const stDesc = Reflect.getOwnPropertyDescriptor(st, prop);
        if (stDesc !== undefined) {
          if ("value" in stDesc) {
            if (!stDesc.writable) return false;
          } else {
            if (!stDesc.set) return false;
            stDesc.set.call(recv, val);
            return true;
          }
        } else {
          const found = findPropDesc(real, prop);
          if (found !== undefined) {
            if ("value" in found.desc) {
              if (!found.desc.writable) return false;
            } else {
              if (!found.desc.set) return false;
              const isOwnReal = found.owner === real;
              const setterArg = isOwnReal ? writeVal(real, prop, val) : val;
              found.desc.set.call(recv === proxy && isOwnReal ? real : recv, setterArg);
              return true;
            }
          } else if (recv === proxy && !Reflect.isExtensible(st)) {
            return false;
          }
        }
        if (recv !== proxy) {
          if (recv === null || (typeof recv !== "object" && typeof recv !== "function")) return false;
          const rDesc = Reflect.getOwnPropertyDescriptor(recv, prop);
          if (rDesc !== undefined) {
            if (!("value" in rDesc) || !rDesc.writable) return false;
            return Reflect.defineProperty(recv, prop, { value: val });
          }
          if (!Reflect.isExtensible(recv)) return false;
          return Reflect.defineProperty(recv, prop, {
            value: val,
            writable: true,
            enumerable: true,
            configurable: true,
          });
        }
        const next = writeVal(real, prop, val);
        if (!Reflect.set(real, prop, next, real)) return false;
        if (isArr && prop === "length") {
          const lenDesc = Reflect.getOwnPropertyDescriptor(st, "length");
          if (lenDesc && lenDesc.writable) Reflect.defineProperty(st, "length", { value: real.length });
        } else if (stDesc !== undefined && "value" in stDesc) {
          Reflect.defineProperty(st, prop, { value: val });
        }
        return true;
      },
      has(st, prop) {
        return Reflect.has(st, prop) || Reflect.has(real, prop);
      },
      ownKeys(st) {
        if (!Reflect.isExtensible(st)) return Reflect.ownKeys(st);
        if (isArr) {
          const lenDesc = Reflect.getOwnPropertyDescriptor(st, "length");
          if (lenDesc && lenDesc.writable && st.length !== real.length) {
            Reflect.defineProperty(st, "length", { value: real.length });
          }
        }
        const keys = Reflect.ownKeys(real);
        const stKeys = Reflect.ownKeys(st);
        for (let i = 0; i < stKeys.length; i++) {
          if (!Reflect.getOwnPropertyDescriptor(real, stKeys[i])) keys.push(stKeys[i]);
        }
        return keys;
      },
      getOwnPropertyDescriptor(st, prop) {
        const stDesc = Reflect.getOwnPropertyDescriptor(st, prop);
        if (stDesc !== undefined) {
          if (!stDesc.configurable && "value" in stDesc && !stDesc.writable) return stDesc;
          if (isArr && prop === "length") {
            const realLen = real.length;
            if (stDesc.writable && stDesc.value !== realLen) Reflect.defineProperty(st, "length", { value: realLen });
            return Reflect.getOwnPropertyDescriptor(st, "length");
          }
          const liveDesc = Reflect.getOwnPropertyDescriptor(real, prop);
          if (liveDesc === undefined) return stDesc;
          if ("value" in stDesc) {
            return {
              value: "value" in liveDesc ? readVal(real, prop, liveDesc.value) : stDesc.value,
              writable: stDesc.writable,
              enumerable: stDesc.enumerable,
              configurable: stDesc.configurable,
            };
          }
          return stDesc;
        }
        if (!Reflect.isExtensible(st)) return undefined;
        let desc = Reflect.getOwnPropertyDescriptor(real, prop);
        if (desc === undefined) return undefined;
        if ("value" in desc) {
          desc = { ...desc, value: readVal(real, prop, desc.value) };
        }
        if (!desc.configurable) {
          if (!desc.writable && "value" in desc && Reflect.isExtensible(st)) {
            Reflect.defineProperty(st, prop, desc);
            return Reflect.getOwnPropertyDescriptor(st, prop);
          }
          return { ...desc, configurable: true };
        }
        return desc;
      },
      defineProperty(st, prop, desc) {
        const stDesc = Reflect.getOwnPropertyDescriptor(st, prop);
        if (!Reflect.isExtensible(st) && stDesc === undefined) return false;
        if (isArr && prop === "length") {
          if (stDesc && !stDesc.writable) return Reflect.defineProperty(st, "length", desc);
          if (stDesc && stDesc.writable) Reflect.defineProperty(st, "length", { value: real.length });
          if (!Reflect.defineProperty(real, "length", desc)) return false;
          return Reflect.defineProperty(st, "length", desc);
        }
        const hasVal = "value" in desc;
        const hasAcc = "get" in desc || "set" in desc;
        if (hasVal && hasAcc) {
          return Reflect.defineProperty(st, prop, desc);
        }
        if (stDesc !== undefined && !stDesc.configurable) {
          if ("value" in stDesc && !stDesc.writable) {
            return Reflect.defineProperty(st, prop, desc);
          }
          if (desc.configurable === true) return false;
          if ("enumerable" in desc && desc.enumerable !== stDesc.enumerable) return false;
          if ("value" in stDesc ? hasAcc : hasVal) return false;
          if (!("value" in stDesc)) {
            return Reflect.defineProperty(st, prop, desc);
          }
          const realDesc = Reflect.getOwnPropertyDescriptor(real, prop);
          if (hasVal) {
            const next = writeVal(real, prop, desc.value);
            const realArg = { ...desc, value: next };
            if (realArg.configurable === false && (!realDesc || realDesc.configurable !== false)) {
              delete realArg.configurable;
            }
            if (realArg.writable === false && (!realDesc || realDesc.writable !== false)) {
              delete realArg.writable;
            }
            if (!Reflect.defineProperty(real, prop, realArg)) return false;
          }
          if (!hasVal && !hasAcc && realDesc !== undefined && "value" in realDesc) {
            Reflect.defineProperty(st, prop, { value: readVal(real, prop, realDesc.value) });
          }
          return Reflect.defineProperty(st, prop, desc);
        }
        const rawVal = hasVal ? writeVal(real, prop, desc.value) : undefined;
        const realDesc = Reflect.getOwnPropertyDescriptor(real, prop);
        const realArg = hasVal
          ? { ...desc, value: rawVal }
          : (hasAcc ? wrapAccDesc(prop, desc) : { ...desc });
        if (realDesc === undefined) {
          if (realArg.configurable === undefined || realArg.configurable === false) realArg.configurable = true;
          if (hasVal && (realArg.writable === undefined || realArg.writable === false)) realArg.writable = true;
          if (realArg.enumerable === undefined) realArg.enumerable = false;
        } else {
          if (realArg.configurable === false && realDesc.configurable !== false) delete realArg.configurable;
          if (realArg.writable === false && realDesc.writable !== false) delete realArg.writable;
        }
        if (!Reflect.defineProperty(real, prop, realArg)) return false;
        const locksSt =
          hasAcc ||
          desc.configurable === false ||
          desc.writable === false ||
          (realDesc === undefined && desc.configurable !== true && hasVal);
        if (stDesc !== undefined || !Reflect.isExtensible(st) || locksSt) {
          if (stDesc === undefined) {
            if (realDesc !== undefined) {
              const base = "value" in realDesc
                ? { ...realDesc, value: readVal(real, prop, realDesc.value) }
                : { ...realDesc };
              Reflect.defineProperty(st, prop, base);
            } else if (!hasVal && !hasAcc) {
              Reflect.defineProperty(st, prop, { enumerable: false, writable: true, configurable: true });
            }
          } else if ("value" in stDesc && !hasVal && !hasAcc && realDesc !== undefined && "value" in realDesc) {
            Reflect.defineProperty(st, prop, { value: readVal(real, prop, realDesc.value) });
          }
          return Reflect.defineProperty(st, prop, desc);
        }
        return true;
      },
      deleteProperty(st, prop) {
        const stDesc = Reflect.getOwnPropertyDescriptor(st, prop);
        if (stDesc !== undefined && !stDesc.configurable) return false;
        if (!Reflect.deleteProperty(real, prop)) return false;
        if (stDesc !== undefined) Reflect.deleteProperty(st, prop);
        return true;
      },
      preventExtensions(st) {
        if (isArr) {
          const lenDesc = Reflect.getOwnPropertyDescriptor(st, "length");
          if (lenDesc && lenDesc.writable) Reflect.defineProperty(st, "length", { value: real.length });
        }
        const keys = Reflect.ownKeys(real);
        for (let i = 0; i < keys.length; i++) {
          const key = keys[i];
          if (isArr && key === "length") continue;
          const stDesc = Reflect.getOwnPropertyDescriptor(st, key);
          if (stDesc !== undefined) {
            if (!stDesc.configurable || !("value" in stDesc)) continue;
            const liveDesc = Reflect.getOwnPropertyDescriptor(real, key);
            if (liveDesc !== undefined && "value" in liveDesc) {
              Reflect.defineProperty(st, key, { value: readVal(real, key, liveDesc.value) });
            }
            continue;
          }
          let desc = Reflect.getOwnPropertyDescriptor(real, key);
          if (desc === undefined) continue;
          if ("value" in desc) {
            desc = { ...desc, value: readVal(real, key, desc.value) };
          }
          Reflect.defineProperty(st, key, desc);
        }
        return Reflect.preventExtensions(st);
      },
      isExtensible(st) {
        return Reflect.isExtensible(st);
      },
    });
    return proxy;
  };
  const k = spec.k;
  let proxy;
  if (k === "tbuf") {
    const hdr = spec.h;
    const elem = spec.c;
    proxy = makeMembrane(
      value,
      (_t, prop, raw) => {
        if (!isIdx(prop)) return raw;
        const c = prop === "0" ? hdr : elem;
        return c ? conv(c, raw, out, true) : raw;
      },
      (_t, prop, val) => {
        if (!isIdx(prop)) return val;
        const c = prop === "0" ? hdr : elem;
        return c ? conv(c, val, !out, false) : val;
      },
    );
  } else if (k === "tail") {
    const tailPtrSpec = { k: "tailptr", h: spec.h, c: spec.c };
    proxy = makeMembrane(
      value,
      (_t, prop, raw) => (prop === "$p" && raw !== null && typeof raw === "object"
        ? globalThis.__rt._bstr_wrap(raw, tailPtrSpec, out)
        : raw),
      (_t, _prop, val) => val,
    );
  } else if (k === "tailptr") {
    const tbufSpec = { k: "tbuf", h: spec.h, c: spec.c };
    proxy = makeMembrane(
      value,
      (_t, prop, raw) => {
        if (prop === "$b" && raw !== null && typeof raw === "object") {
          if (globalThis.__rt._bv !== null) raw = globalThis.__rt._bv.unwrap_buf(raw);
          if (Array.isArray(raw)) {
            if (Object.isFrozen(raw) && raw.length === 0) return raw;
            return globalThis.__rt._bstr_wrap(raw, tbufSpec, out);
          }
        }
        return raw;
      },
      (_t, _prop, val) => val,
    );
  } else if (k === "slice") {
    const elem = spec.c;
    proxy = makeMembrane(
      value,
      (_t, prop, raw) => {
        if (prop === "$b" && raw !== null && typeof raw === "object") {
          if (globalThis.__rt._bv !== null) raw = globalThis.__rt._bv.unwrap_buf(raw);
          if (Array.isArray(raw) && Object.isFrozen(raw) && raw.length === 0) return raw;
          return globalThis.__rt._bstr_wrap(raw, { k: "a", c: elem }, out);
        }
        return raw;
      },
      (_t, _prop, val) => val,
    );
  } else if (k === "slot") {
    const elem = spec.c;
    const arrSpecKey = globalThis.__rt._bstr_spec_key({ k: "a", c: elem });
    let partialCache;
    proxy = makeMembrane(
      value,
      (t, prop, raw) => {
        if (prop === "$b" && raw !== null && typeof raw === "object") {
          if (globalThis.__rt._bv !== null) raw = globalThis.__rt._bv.unwrap_buf(raw);
          if (unwrap.has(raw)) return unwrap.get(raw);
          if (Array.isArray(raw) && Object.isFrozen(raw) && raw.length === 0) return raw;
          const rawMap = cache.get(raw);
          const existing = rawMap !== undefined ? rawMap.get(arrSpecKey) : undefined;
          if (existing !== undefined) return existing;
          const key = t.$o;
          if (partialCache !== undefined && partialCache[0] === raw && partialCache[1] === key) {
            return partialCache[2];
          }
          const slotKey = String(key);
          const p = makeMembrane(
            raw,
            (_bt, bprop, braw) => (bprop === slotKey && elem ? conv(elem, braw, out, out) : braw),
            (_bt, bprop, bval) => (bprop === slotKey && elem ? conv(elem, bval, !out, false) : bval),
          );
          rev.set(p, raw);
          partialCache = [raw, key, p];
          return p;
        }
        return raw;
      },
      (_t, _prop, val) => val,
    );
  } else {
    const fieldsFor = (t) => {
      if (k === "e") {
        const tag = t.TAG;
        return typeof tag === "string" && has.call(spec.v, tag) ? spec.v[tag] : null;
      }
      return k === "o" ? spec.f : null;
    };
    proxy = makeMembrane(
      value,
      (t, prop, raw) => {
        if (k === "a") {
          return isIdx(prop) && spec.c ? conv(spec.c, raw, out, true) : raw;
        }
        if (typeof prop === "string") {
          const fields = fieldsFor(t);
          if (fields !== null && has.call(fields, prop)) {
            return conv(fields[prop], raw, out, out);
          }
        }
        return raw;
      },
      (t, prop, val) => {
        if (k === "a") {
          return isIdx(prop) && spec.c ? conv(spec.c, val, !out, false) : val;
        }
        if (typeof prop === "string") {
          const fields = fieldsFor(t);
          if (fields !== null && has.call(fields, prop)) {
            return conv(fields[prop], val, !out, false);
          }
        }
        return val;
      },
    );
  }
  if (perObj === undefined) {
    perObj = new Map();
    cache.set(value, perObj);
  }
  perObj.set(specKey, proxy);
  rev.set(proxy, value);
  return proxy;
};

globalThis.__rt.bstr_ref = (value, spec) => globalThis.__rt._bstr_wrap(value, spec, true);
globalThis.__rt.bstr_ref_in = (value, spec) => globalThis.__rt._bstr_wrap(value, spec, false);

// ---------------------------------------------------------------------------
// Host UTF-16 string carrier (`StrWireRepr::HostUtf16`) & UTF-16 slice codecs
// ---------------------------------------------------------------------------

// hstr_in(s): ensures well-formed UTF-16 (lone surrogates -> U+FFFD, matching
// WHATWG TextEncoder / bstr_in) while keeping native JS UTF-16 strings intact.
globalThis.__rt.hstr_in = (s) => {
  if (typeof s !== "string") return s;
  if (_hstr_has_twf) return s.toWellFormed();
  const n = s.length;
  let out = null;
  let start = 0;
  for (let i = 0; i < n; i++) {
    const c = s.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdfff) {
      if (c <= 0xdbff && i + 1 < n) {
        const next = s.charCodeAt(i + 1);
        if (next >= 0xdc00 && next <= 0xdfff) {
          i++;
          continue;
        }
      }
      if (out === null) out = "";
      if (i > start) out += s.slice(start, i);
      out += "\ufffd";
      start = i + 1;
    }
  }
  if (out === null) return s;
  if (start < n) out += s.slice(start);
  return out;
};
const _hstr_has_twf = typeof String.prototype.toWellFormed === "function";

globalThis.__rt.hstr_trim_start = (s) => {
  const n = s.length;
  let i = 0;
  while (i < n && _hstr_is_ws(s.charCodeAt(i))) i++;
  return i === 0 ? s : s.slice(i);
};
function _hstr_is_ws(c) {
  return (
    c === 0x20 ||
    (c >= 0x09 && c <= 0x0d) ||
    c === 0x85 ||
    c === 0xa0 ||
    c === 0x1680 ||
    (c >= 0x2000 && c <= 0x200a) ||
    c === 0x2028 ||
    c === 0x2029 ||
    c === 0x202f ||
    c === 0x205f ||
    c === 0x3000
  );
}

globalThis.__rt.hstr_trim_end = (s) => {
  let j = s.length;
  while (j > 0 && _hstr_is_ws(s.charCodeAt(j - 1))) j--;
  return j === s.length ? s : s.slice(0, j);
};

globalThis.__rt.hstr_trim = (s) => {
  const n = s.length;
  let i = 0;
  while (i < n && _hstr_is_ws(s.charCodeAt(i))) i++;
  let j = n;
  while (j > i && _hstr_is_ws(s.charCodeAt(j - 1))) j--;
  return i === 0 && j === n ? s : s.slice(i, j);
};

// hstr_cmp(a, b): exact Rust UTF-8 / code-point `Ord` over well-formed UTF-16.
globalThis.__rt.hstr_cmp = (a, b) => {
  if (a === b) return 0;
  const la = a.length;
  const lb = b.length;
  const n = la < lb ? la : lb;
  for (let i = 0; i < n; i++) {
    const ca = a.charCodeAt(i);
    const cb = b.charCodeAt(i);
    if (ca !== cb) {
      if ((ca | cb) < 0xd800) return ca < cb ? -1 : 1;
      const ka = ca < 0xd800 ? ca : ca < 0xe000 ? ca + 0x2000 : ca - 0x0800;
      const kb = cb < 0xd800 ? cb : cb < 0xe000 ? cb + 0x2000 : cb - 0x0800;
      return ka < kb ? -1 : 1;
    }
  }
  return la < lb ? -1 : la > lb ? 1 : 0;
};

// utf8_byte_len(s): exact UTF-8 byte length of a well-formed UTF-16 string.
// Fast paths return 0 for empty strings, `s.length` for short pure-ASCII strings
// without leaving JS, and `Buffer.byteLength` on Node for long strings (> 64 units).
globalThis.__rt.utf8_byte_len = (s) => {
  const n = s.length;
  if (n === 0) return 0;
  if (n > 64 && _utf8_blen_buf !== null) return _utf8_blen_buf(s);
  let i = 0;
  if (n <= 64) {
    let o = 0;
    const n4 = n & ~3;
    for (; i < n4; i += 4) {
      o |= s.charCodeAt(i) | s.charCodeAt(i + 1) | s.charCodeAt(i + 2) | s.charCodeAt(i + 3);
    }
    for (; i < n; i++) o |= s.charCodeAt(i);
    if (o < 128) return n;
    i = 0;
  } else {
    while (i < n && s.charCodeAt(i) < 128) i++;
    if (i === n) return n;
  }
  let bytes = i;
  for (; i < n; i++) {
    const c = s.charCodeAt(i);
    if (c < 0x80) {
      bytes += 1;
    } else if (c < 0x800) {
      bytes += 2;
    } else if ((c & 0xfc00) === 0xd800 && i + 1 < n && (s.charCodeAt(i + 1) & 0xfc00) === 0xdc00) {
      bytes += 4;
      i++;
    } else {
      bytes += 3;
    }
  }
  return bytes;
};
const _utf8_blen_buf =
  typeof Buffer === "function" && typeof Buffer.byteLength === "function"
    ? (s) => Buffer.byteLength(s, "utf8")
    : null;

// utf8_cmp_utf16(a, b): exact Rust UTF-8 byte-order comparison over well-formed UTF-16.
// Remaps BMP 0xE000..=0xFFFF below astral surrogates 0xD800..=0xDFFF so U+E000..=U+FFFF
// sorts before U+10000..=U+10FFFF, matching UTF-8 byte order for every valid Unicode string.
globalThis.__rt.utf8_cmp_utf16 = (a, b) => {
  if (a === b) return 0;
  const la = a.length;
  const lb = b.length;
  const n = la < lb ? la : lb;
  for (let i = 0; i < n; i++) {
    const ca = a.charCodeAt(i);
    const cb = b.charCodeAt(i);
    if (ca !== cb) {
      if ((ca | cb) < 0xd800) return ca < cb ? -1 : 1;
      const ka = ca >= 0xe000 ? ca - 0x0800 : ca >= 0xd800 ? ca + 0x2000 : ca;
      const kb = cb >= 0xe000 ? cb - 0x0800 : cb >= 0xd800 ? cb + 0x2000 : cb;
      return ka < kb ? -1 : 1;
    }
  }
  return la < lb ? -1 : 1;
};

// Validates a `&[u16]` slice (returns `null` on any lone surrogate) and yields a
// well-formed UTF-16 host string.
globalThis.__rt.hstr_from_utf16 = (buf, off, len) => {
  if (len <= 0) return "";
  if (_u16_validate_and_ascii(buf, off, len) < 0) return null;
  return _u16_to_str(buf, off, len);
};
let _hstr_u16_chunk = null;
function _u16_validate_and_ascii(buf, off, len) {
  let o = 0;
  for (let i = 0; i < len; i++) {
    const u = buf[off + i] & 0xffff;
    o |= u;
    if (u >= 0xd800 && u <= 0xdfff) {
      if (u <= 0xdbff && i + 1 < len) {
        const next = buf[off + i + 1] & 0xffff;
        if (next >= 0xdc00 && next <= 0xdfff) {
          i++;
          continue;
        }
      }
      return -1;
    }
  }
  return o < 128 ? 1 : 0;
}
function _u16_to_str_16(b, o, n) {
  switch (n) {
    case 1: return String.fromCharCode(b[o] & 0xffff);
    case 2: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff);
    case 3: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff);
    case 4: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff);
    case 5: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff);
    case 6: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff);
    case 7: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff);
    case 8: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff);
    case 9: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff, b[o + 8] & 0xffff);
    case 10: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff, b[o + 8] & 0xffff, b[o + 9] & 0xffff);
    case 11: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff, b[o + 8] & 0xffff, b[o + 9] & 0xffff, b[o + 10] & 0xffff);
    case 12: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff, b[o + 8] & 0xffff, b[o + 9] & 0xffff, b[o + 10] & 0xffff, b[o + 11] & 0xffff);
    case 13: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff, b[o + 8] & 0xffff, b[o + 9] & 0xffff, b[o + 10] & 0xffff, b[o + 11] & 0xffff, b[o + 12] & 0xffff);
    case 14: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff, b[o + 8] & 0xffff, b[o + 9] & 0xffff, b[o + 10] & 0xffff, b[o + 11] & 0xffff, b[o + 12] & 0xffff, b[o + 13] & 0xffff);
    case 15: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff, b[o + 8] & 0xffff, b[o + 9] & 0xffff, b[o + 10] & 0xffff, b[o + 11] & 0xffff, b[o + 12] & 0xffff, b[o + 13] & 0xffff, b[o + 14] & 0xffff);
    default: return String.fromCharCode(b[o] & 0xffff, b[o + 1] & 0xffff, b[o + 2] & 0xffff, b[o + 3] & 0xffff, b[o + 4] & 0xffff, b[o + 5] & 0xffff, b[o + 6] & 0xffff, b[o + 7] & 0xffff, b[o + 8] & 0xffff, b[o + 9] & 0xffff, b[o + 10] & 0xffff, b[o + 11] & 0xffff, b[o + 12] & 0xffff, b[o + 13] & 0xffff, b[o + 14] & 0xffff, b[o + 15] & 0xffff);
  }
}
function _u16_to_str(buf, off, len) {
  if (len <= 0) return "";
  if (len <= 16) return _u16_to_str_16(buf, off, len);
  if (len <= 32) {
    return _u16_to_str_16(buf, off, 16) + _u16_to_str_16(buf, off + 16, len - 16);
  }
  if (buf instanceof Uint16Array) {
    let out = "";
    for (let at = 0; at < len; at += 4096) {
      const end = len < at + 4096 ? len : at + 4096;
      out += String.fromCharCode.apply(null, buf.subarray(off + at, off + end));
    }
    return out;
  }
  if (_hstr_u16_chunk === null) _hstr_u16_chunk = new Uint16Array(4096);
  const chunk = _hstr_u16_chunk;
  let out = "";
  for (let at = 0; at < len; at += 4096) {
    const n = len - at < 4096 ? len - at : 4096;
    for (let i = 0; i < n; i++) chunk[i] = buf[off + at + i] & 0xffff;
    out += String.fromCharCode.apply(null, chunk.subarray(0, n));
  }
  return out;
}

// Validates a `&[u16]` slice (returns `null` on any lone surrogate) and yields a
// Latin-1 UTF-8 byte string; pure ASCII slices skip UTF-8 re-encoding.
globalThis.__rt.bstr_from_utf16 = (buf, off, len) => {
  if (len <= 0) return "";
  const kind = _u16_validate_and_ascii(buf, off, len);
  if (kind < 0) return null;
  const s = _u16_to_str(buf, off, len);
  return kind === 1 ? s : globalThis.__rt.bstr_in(s);
};

globalThis.__rt.hstr_to_u16_vec = (s, start, end, extra) => {
  const hasExtra = extra !== 0 ? 1 : 0;
  const total = (end - start) + hasExtra;
  if (total <= 0) return { buf: _hstr_empty_u16, len: 0 };
  const buf = new Uint16Array(total);
  let dst = 0;
  if (hasExtra) buf[dst++] = extra;
  for (let i = start; i < end; i++) buf[dst++] = s.charCodeAt(i);
  return { buf, len: total };
};
const _hstr_empty_u16 = new Uint16Array(0);

globalThis.__rt.bstr_to_u16_vec = (s, start, end, extra) => {
  const sub = start === 0 && end === s.length ? s : s.slice(start, end);
  const host = globalThis.__rt.bstr_out(sub);
  return globalThis.__rt.hstr_to_u16_vec(host, 0, host.length, extra);
};

globalThis.__rt.hstr_extend_u16_vec = (v, s, start, end, extra) => {
  const hasExtra = extra !== 0 ? 1 : 0;
  const add = (end - start) + hasExtra;
  if (add <= 0) return;
  const need = v.len + add;
  if (need > 0x3fffffff) globalThis.__rt.alloc_error(need, 2);
  let buf = v.buf;
  if (need > buf.length) {
    let cap = buf.length === 0 ? 8 : buf.length * 2;
    if (cap < need) cap = need;
    const next = new Uint16Array(cap);
    if (v.len > 0) next.set(buf.subarray(0, v.len));
    v.buf = next;
    buf = next;
  }
  let dst = v.len;
  if (hasExtra) buf[dst++] = extra;
  for (let i = start; i < end; i++) buf[dst++] = s.charCodeAt(i);
  v.len = need;
};

globalThis.__rt.bstr_extend_u16_vec = (v, s, start, end, extra) => {
  const sub = start === 0 && end === s.length ? s : s.slice(start, end);
  const host = globalThis.__rt.bstr_out(sub);
  globalThis.__rt.hstr_extend_u16_vec(v, host, 0, host.length, extra);
};

globalThis.__rt.hstr_from_utf16_lossy = (buf, off, len) => {
  if (len <= 0) return "";
  if (_u16_validate_and_ascii(buf, off, len) >= 0) return _u16_to_str(buf, off, len);
  if (_hstr_u16_chunk === null) _hstr_u16_chunk = new Uint16Array(4096);
  const chunk = _hstr_u16_chunk;
  let out = "";
  let pos = 0;
  for (let i = 0; i < len; i++) {
    const u = buf[off + i] & 0xffff;
    if (u >= 0xd800 && u <= 0xdfff) {
      if (u <= 0xdbff && i + 1 < len) {
        const next = buf[off + i + 1] & 0xffff;
        if (next >= 0xdc00 && next <= 0xdfff) {
          if (pos + 2 > 4096) {
            out += String.fromCharCode.apply(null, chunk.subarray(0, pos));
            pos = 0;
          }
          chunk[pos++] = u;
          chunk[pos++] = next;
          i++;
          continue;
        }
      }
      if (pos >= 4096) {
        out += String.fromCharCode.apply(null, chunk.subarray(0, pos));
        pos = 0;
      }
      chunk[pos++] = 0xfffd;
    } else {
      if (pos >= 4096) {
        out += String.fromCharCode.apply(null, chunk.subarray(0, pos));
        pos = 0;
      }
      chunk[pos++] = u;
    }
  }
  if (pos > 0) out += String.fromCharCode.apply(null, chunk.subarray(0, pos));
  return out;
};

globalThis.__rt.bstr_from_utf16_lossy = (buf, off, len) => {
  if (len <= 0) return "";
  const kind = _u16_validate_and_ascii(buf, off, len);
  if (kind === 1) return _u16_to_str(buf, off, len);
  const s =
    kind === 0
      ? _u16_to_str(buf, off, len)
      : globalThis.__rt.hstr_from_utf16_lossy(buf, off, len);
  return globalThis.__rt.bstr_in(s);
};

globalThis.__rt.str_eq_ignore_ascii_case = (a, b) => {
  const n = a.length;
  if (n !== b.length) return false;
  if (a === b) return true;
  for (let i = 0; i < n; i++) {
    let ca = a.charCodeAt(i);
    let cb = b.charCodeAt(i);
    if (ca === cb) continue;
    if (ca >= 65 && ca <= 90) ca |= 32;
    if (cb >= 65 && cb <= 90) cb |= 32;
    if (ca !== cb) return false;
  }
  return true;
};

function _is_ascii_ws(c) {
  return c === 32 || (c >= 9 && c <= 13 && c !== 11);
}

globalThis.__rt.str_trim_ascii_start = (s) => {
  const n = s.length;
  let i = 0;
  while (i < n && _is_ascii_ws(s.charCodeAt(i))) i++;
  return i === 0 ? s : s.slice(i);
};

globalThis.__rt.str_trim_ascii_end = (s) => {
  let e = s.length;
  while (e > 0 && _is_ascii_ws(s.charCodeAt(e - 1))) e--;
  return e === s.length ? s : s.slice(0, e);
};

globalThis.__rt.str_trim_ascii = (s) => {
  const n = s.length;
  let i = 0;
  while (i < n && _is_ascii_ws(s.charCodeAt(i))) i++;
  let e = n;
  while (e > i && _is_ascii_ws(s.charCodeAt(e - 1))) e--;
  return i === 0 && e === n ? s : s.slice(i, e);
};

globalThis.__rt.hstr_replace = (s, pat, to, limit) => {
  if (limit === 0) return s;
  const plen = pat.length;
  if (plen === 0) {
    let out = "";
    let i = 0;
    const n = s.length;
    let count = 0;
    while (i < n) {
      if (limit >= 0 && count >= limit) return out + s.slice(i);
      out += to;
      count++;
      const u = s.charCodeAt(i);
      const step = u >= 0xd800 && u <= 0xdbff && i + 1 < n ? 2 : 1;
      out += s.slice(i, i + step);
      i += step;
    }
    if (limit < 0 || count < limit) out += to;
    return out;
  }
  let pos = s.indexOf(pat);
  if (pos < 0) return s;
  let out = "";
  let last = 0;
  let count = 0;
  while (pos >= 0) {
    out += s.slice(last, pos) + to;
    last = pos + plen;
    count++;
    if (limit >= 0 && count >= limit) break;
    pos = s.indexOf(pat, last);
  }
  return out + s.slice(last);
};

globalThis.__rt.hstr_chars_next = (c) => {
  const i = c.i;
  if (i >= c.e) return -1;
  const cp = c.s.codePointAt(i);
  c.i = (i + (cp > 0xffff ? 2 : 1)) | 0;
  return cp;
};

globalThis.__rt.hstr_chars_next_back = (c) => {
  let e = c.e;
  if (e <= c.i) return -1;
  e = (e - 1) | 0;
  const lo = c.s.charCodeAt(e);
  if (lo >= 0xdc00 && lo <= 0xdfff && e > c.i) {
    e = (e - 1) | 0;
    const hi = c.s.charCodeAt(e);
    c.e = e;
    return (((hi - 0xd800) << 10) + (lo - 0xdc00) + 0x10000) | 0;
  }
  c.e = e;
  return lo;
};

globalThis.__rt.hstr_chars_count = (c) => {
  const s = c.s;
  let i = c.i;
  const e = c.e;
  let n = 0;
  while (i < e) {
    const u = s.charCodeAt(i);
    i += u >= 0xd800 && u <= 0xdbff && i + 1 < e ? 2 : 1;
    n++;
  }
  c.i = e;
  return n;
};

globalThis.__rt.bstr_slice_index_of = (s, off, len, byte) => {
  if (len <= 0) return -1;
  const b = byte & 255;
  const end = off + len;
  if (len <= 64) {
    for (let i = off; i < end; i++) if (s.charCodeAt(i) === b) return i - off;
    return -1;
  }
  const pat = String.fromCharCode(b);
  if (end === s.length) {
    const i = s.indexOf(pat, off);
    return i === -1 ? -1 : i - off;
  }
  return s.slice(off, end).indexOf(pat);
};

globalThis.__rt.bstr_slice_contains = (s, off, len, byte) =>
  globalThis.__rt.bstr_slice_index_of(s, off, len, byte) !== -1;

globalThis.__rt.bstr_slice_starts_with = (s, off, len, nbuf, noff, nlen) => {
  if (nlen > len) return false;
  for (let i = 0; i < nlen; i++) {
    if (s.charCodeAt(off + i) !== (nbuf[noff + i] & 255)) return false;
  }
  return true;
};

globalThis.__rt.bstr_slice_ends_with = (s, off, len, nbuf, noff, nlen) => {
  if (nlen > len) return false;
  const base = off + len - nlen;
  for (let i = 0; i < nlen; i++) {
    if (s.charCodeAt(base + i) !== (nbuf[noff + i] & 255)) return false;
  }
  return true;
};

globalThis.__rt.bstr_pop_non_ascii = (s) => {
  const n = s.length;
  let i = n - 1;
  const b0 = s.charCodeAt(i);
  if (b0 < 0x80) return (b0 << 3) | 1;
  i--;
  const b1 = s.charCodeAt(i);
  if ((b1 & 0xc0) !== 0x80) {
    return ((((b1 & 0x1f) << 6) | (b0 & 0x3f)) << 3) | 2;
  }
  i--;
  const b2 = s.charCodeAt(i);
  if ((b2 & 0xc0) !== 0x80) {
    return ((((b2 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b0 & 0x3f)) << 3) | 3;
  }
  i--;
  const b3 = s.charCodeAt(i);
  return ((((b3 & 0x07) << 18) | ((b2 & 0x3f) << 12) | ((b1 & 0x3f) << 6) | (b0 & 0x3f)) << 3) | 4;
};

globalThis.__rt.hstr_is_well_formed = (s) => {
  if (_hstr_has_iwf) return s.isWellFormed();
  const n = s.length;
  for (let i = 0; i < n; i++) {
    const u = s.charCodeAt(i);
    if (u >= 0xd800 && u <= 0xdfff) {
      if (u <= 0xdbff && i + 1 < n) {
        const lo = s.charCodeAt(i + 1);
        if (lo >= 0xdc00 && lo <= 0xdfff) {
          i++;
          continue;
        }
      }
      return false;
    }
  }
  return true;
};
const _hstr_has_iwf = typeof "".isWellFormed === "function";

globalThis.__rt.hstr_to_well_formed = (s) => {
  if (_hstr_has_twf_u) return s.toWellFormed();
  const n = s.length;
  let out = "";
  let last = 0;
  for (let i = 0; i < n; i++) {
    const u = s.charCodeAt(i);
    if (u >= 0xd800 && u <= 0xdfff) {
      if (u <= 0xdbff && i + 1 < n) {
        const lo = s.charCodeAt(i + 1);
        if (lo >= 0xdc00 && lo <= 0xdfff) {
          i++;
          continue;
        }
      }
      out += s.slice(last, i) + "\ufffd";
      last = i + 1;
    }
  }
  return last === 0 ? s : out + s.slice(last);
};
const _hstr_has_twf_u = typeof "".toWellFormed === "function";

globalThis.__rt.ustr_reverse = (s, start, end) => {
  const len = end - start;
  if (len <= 1) return s;
  if (_ustr_rev_buf === null) _ustr_rev_buf = new Uint16Array(1024);
  const buf = _ustr_rev_buf;
  let mid;
  if (len <= 1024) {
    for (let i = 0; i < len; i++) buf[i] = s.charCodeAt(end - 1 - i);
    mid = String.fromCharCode.apply(null, buf.subarray(0, len));
  } else {
    const parts = [];
    for (let at = end; at > start; at -= 1024) {
      const lo = at - 1024 > start ? at - 1024 : start;
      const m = at - lo;
      for (let i = 0; i < m; i++) buf[i] = s.charCodeAt(at - 1 - i);
      parts.push(String.fromCharCode.apply(null, buf.subarray(0, m)));
    }
    mid = parts.join("");
  }
  return (start > 0 ? s.slice(0, start) : "") + mid + (end < s.length ? s.slice(end) : "");
};
let _ustr_rev_buf = null;

