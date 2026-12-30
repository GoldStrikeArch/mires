
// DevTools custom formatters (`globalThis.devtoolsFormatters`) for Mires runtime values.
// Tree-shaken completely (0 bytes) out of release / optimized builds unless explicitly enabled.
globalThis.__rt._install_devtools_formatters = (() => {
  const hasOwn = Object.prototype.hasOwnProperty;
  const getProto = Object.getPrototypeOf;
  const objProto = Object.prototype;
  const isArray = Array.isArray;
  const isView = ArrayBuffer.isView;
  const ownKeys = Object.keys;
  const TAG_SYM = Symbol.for("mires.devtools-formatter.v1");
  const typedArrayTagGetter = (() => {
    try {
      const taProto = getProto(Uint8Array.prototype);
      const desc = taProto ? Object.getOwnPropertyDescriptor(taProto, Symbol.toStringTag) : null;
      return desc && typeof desc.get === "function" ? desc.get : null;
    } catch (_e) {
      return null;
    }
  })();

  const MAX_INLINE_DEPTH = 2;
  const MAX_INLINE_ELEMS = 6;
  const MAX_INLINE_FIELDS = 4;
  const MAX_BODY_ELEMS = 64;
  const MAX_STR_PREVIEW = 80;
  const MAX_STR_BODY = 4096;
  const MAX_CONFIG_DEPTH = 32;

  const STYLE_TYPE = { style: "color: #9b59b6; font-weight: bold;" };
  const STYLE_STR = { style: "color: #c41a16;" };
  const STYLE_NUM = { style: "color: #2e86de;" };
  const STYLE_KEY = { style: "color: #808080;" };
  const STYLE_MUTED = { style: "color: #808080; font-style: italic;" };
  const STYLE_LIST = { style: "list-style-type: none; padding-left: 12px; margin: 0;" };
  const STYLE_EMPTY = {};

  function span(styleObj, text) {
    return ["span", styleObj, text];
  }

  function isPlainObject(v) {
    if (v === null || typeof v !== "object" || isArray(v) || isView(v)) return false;
    const p = getProto(v);
    return p === objProto || p === null || getProto(p) === null;
  }

  function isUint8Array(buf) {
    if (buf instanceof Uint8Array) return true;
    return isView(buf) && typedArrayTagGetter !== null && typedArrayTagGetter.call(buf) === "Uint8Array";
  }

  function isNonNegInt(n) {
    return typeof n === "number" && Number.isFinite(n) && n >= 0 && n === Math.floor(n);
  }

  function getConfigDepth(config) {
    if (
      config !== null &&
      typeof config === "object" &&
      hasOwn.call(config, "miresDepth") &&
      typeof config.miresDepth === "number" &&
      config.miresDepth >= 0
    ) {
      return config.miresDepth;
    }
    return 0;
  }

  function nextConfig(depth) {
    return { miresDepth: depth + 1 };
  }

  function typedArrayName(buf) {
    if (!isView(buf)) return null;
    if (buf instanceof Uint8Array) return "u8";
    if (buf instanceof Int8Array) return "i8";
    if (buf instanceof Uint16Array) return "u16";
    if (buf instanceof Int16Array) return "i16";
    if (buf instanceof Uint32Array) return "u32";
    if (buf instanceof Int32Array) return "i32";
    if (buf instanceof Float32Array) return "f32";
    if (buf instanceof Float64Array) return "f64";
    if (typedArrayTagGetter !== null) {
      const tag = typedArrayTagGetter.call(buf);
      if (tag === "Uint8Array" || tag === "Uint8ClampedArray") return "u8";
      if (tag === "Int8Array") return "i8";
      if (tag === "Uint16Array") return "u16";
      if (tag === "Int16Array") return "i16";
      if (tag === "Uint32Array") return "u32";
      if (tag === "Int32Array") return "i32";
      if (tag === "Float32Array") return "f32";
      if (tag === "Float64Array") return "f64";
      if (tag === "BigInt64Array") return "i64";
      if (tag === "BigUint64Array") return "u64";
    }
    return null;
  }

  function isSliceKey(k) {
    return k === "$b" || k === "$o" || k === "$l" || k === "$s";
  }

  function isSlotKey(k) {
    return (
      k === "$b" ||
      k === "$o" ||
      k === "$s" ||
      k === "$w" ||
      k === "$f" ||
      k === "$pr" ||
      k === "$es" ||
      k === "$sk" ||
      k === "$pv" ||
      k === "$ps" ||
      k === "$po" ||
      k === "$fp" ||
      k === "$fk" ||
      k === "$bo" ||
      k === "$se"
    );
  }

  function decodeUtf8From(getByte, totalLen, maxBytes, requirePrintable) {
    let out = "";
    const codes = [];
    let i = 0;
    while (i < totalLen) {
      if (i >= maxBytes) break;
      const b0 = getByte(i);
      if (typeof b0 !== "number" || b0 < 0 || b0 > 255 || (b0 | 0) !== b0) return null;
      i += 1;
      if (b0 < 0x80) {
        if (requirePrintable && ((b0 < 0x20 && b0 !== 0x09 && b0 !== 0x0a && b0 !== 0x0d) || b0 === 0x7f)) {
          return null;
        }
        codes.push(b0);
      } else if (b0 >= 0xc2 && b0 <= 0xdf) {
        if (i >= totalLen) return null;
        const b1 = getByte(i++);
        if ((b1 & 0xc0) !== 0x80) return null;
        codes.push(((b0 & 0x1f) << 6) | (b1 & 0x3f));
      } else if (b0 >= 0xe0 && b0 <= 0xef) {
        if (i + 1 >= totalLen) return null;
        const b1 = getByte(i++);
        const b2 = getByte(i++);
        const b1Lo = b0 === 0xe0 ? 0xa0 : 0x80;
        const b1Hi = b0 === 0xed ? 0x9f : 0xbf;
        if (b1 < b1Lo || b1 > b1Hi || (b2 & 0xc0) !== 0x80) return null;
        codes.push(((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f));
      } else if (b0 >= 0xf0 && b0 <= 0xf4) {
        if (i + 2 >= totalLen) return null;
        const b1 = getByte(i++);
        const b2 = getByte(i++);
        const b3 = getByte(i++);
        const b1Lo = b0 === 0xf0 ? 0x90 : 0x80;
        const b1Hi = b0 === 0xf4 ? 0x8f : 0xbf;
        if (b1 < b1Lo || b1 > b1Hi || (b2 & 0xc0) !== 0x80 || (b3 & 0xc0) !== 0x80) return null;
        const cp =
          (((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f)) -
          0x10000;
        codes.push(0xd800 | (cp >> 10));
        codes.push(0xdc00 | (cp & 0x3ff));
      } else {
        return null;
      }
      if (codes.length >= 2048) {
        out += String.fromCharCode.apply(null, codes);
        codes.length = 0;
      }
    }
    if (codes.length > 0) out += String.fromCharCode.apply(null, codes);
    return { text: out, truncated: i < totalLen };
  }

  function decodeByteStr(str, maxBytes) {
    const n = str.length;
    const limit = n < maxBytes ? n : maxBytes;
    let ascii = true;
    for (let i = 0; i < limit; i++) {
      const c = str.charCodeAt(i);
      if (c > 255) return null;
      if (c >= 128) {
        ascii = false;
        break;
      }
    }
    if (ascii) {
      return { text: limit === n ? str : str.slice(0, limit), truncated: limit < n };
    }
    return decodeUtf8From(
      function(idx) {
        return str.charCodeAt(idx);
      },
      n,
      maxBytes,
      false,
    );
  }

  function quoteRustString(str, maxChars) {
    let out = "\"";
    const n = str.length;
    let count = 0;
    let truncated = false;
    for (let i = 0; i < n; i++) {
      if (count >= maxChars) {
        truncated = true;
        break;
      }
      const c = str.charCodeAt(i);
      if (c === 0x22) out += "\\\"";
      else if (c === 0x5c) out += "\\\\";
      else if (c === 0x0a) out += "\\n";
      else if (c === 0x0d) out += "\\r";
      else if (c === 0x09) out += "\\t";
      else if (c === 0x00) out += "\\0";
      else if (c < 0x20 || c === 0x7f) {
        const hex = c.toString(16);
        out += hex.length < 2 ? "\\x0" + hex : "\\x" + hex;
      } else if (c >= 0xd800 && c <= 0xdbff && i + 1 < n) {
        out += str.charAt(i) + str.charAt(i + 1);
        i += 1;
      } else {
        out += str.charAt(i);
      }
      count += 1;
    }
    if (truncated) out += "...";
    out += "\"";
    return out;
  }

  function readSlotTarget(slot) {
    const buf = slot.$b;
    const off = slot.$o;
    if (buf === null || typeof buf !== "object") {
      return { ok: false, value: undefined };
    }
    if (typeof off === "string") {
      if (!hasOwn.call(buf, off)) return { ok: false, value: undefined };
      return { ok: true, value: buf[off] };
    }
    if (typeof off === "number") {
      if (isArray(buf)) {
        if (off < 0 || off >= buf.length) return { ok: false, value: undefined };
        return { ok: true, value: buf[off] };
      }
      if (isView(buf) && typedArrayName(buf) !== null) {
        if (off < 0 || off >= buf.length) return { ok: false, value: undefined };
        return { ok: true, value: buf[off] };
      }
      if (hasOwn.call(buf, String(off))) {
        return { ok: true, value: buf[off] };
      }
    }
    return { ok: false, value: undefined };
  }

  function matchStdVec(obj) {
    if (!isPlainObject(obj)) return null;
    const keys = ownKeys(obj);
    if (keys.length !== 2 || !hasOwn.call(obj, "buf") || !hasOwn.call(obj, "len")) return null;
    const len = obj.len;
    if (!isNonNegInt(len)) return null;
    const rawVec = obj.buf;
    if (!isPlainObject(rawVec) || !hasOwn.call(rawVec, "inner")) return null;
    const rvKeys = ownKeys(rawVec);
    for (let i = 0; i < rvKeys.length; i++) {
      if (rvKeys[i] !== "inner" && rvKeys[i] !== "_marker") return null;
    }
    const inner = rawVec.inner;
    if (!isPlainObject(inner) || !hasOwn.call(inner, "ptr") || !hasOwn.call(inner, "cap")) {
      return null;
    }
    const inKeys = ownKeys(inner);
    for (let i = 0; i < inKeys.length; i++) {
      if (inKeys[i] !== "ptr" && inKeys[i] !== "cap" && inKeys[i] !== "alloc") return null;
    }
    const cap = inner.cap;
    if (!isNonNegInt(cap) || cap < len) return null;
    const ptr = inner.ptr;
    let buf = null;
    let off = 0;
    if (isPlainObject(ptr) && hasOwn.call(ptr, "$b") && hasOwn.call(ptr, "$o") && typeof ptr.$o === "number") {
      buf = ptr.$b;
      off = ptr.$o;
    } else if (typeof ptr === "number") {
      if (len !== 0) return null;
    } else {
      return null;
    }
    return { buf: buf, off: off, len: len, cap: cap };
  }

  function isTupleKeySet(keys) {
    const n = keys.length;
    if (n === 0) return false;
    let underscore = true;
    let bare = true;
    for (let i = 0; i < n; i++) {
      if (keys[i] !== "_" + i) underscore = false;
      if (keys[i] !== String(i)) bare = false;
    }
    return underscore || bare;
  }

  function classify(obj) {
    if (obj === null || typeof obj !== "object") return null;
    if (isArray(obj) || isView(obj)) return null;

    const proto = getProto(obj);
    const plainProto = proto === objProto || proto === null || getProto(proto) === null;
    if (!plainProto) {
      const parentProto = typeof proto === "object" ? getProto(proto) : null;
      if (
        parentProto !== null &&
        (parentProto === objProto || getProto(parentProto) === null) &&
        hasOwn.call(proto, "constructor") &&
        typeof proto.constructor === "function"
      ) {
        const ctorName = proto.constructor.name;
        if (
          typeof ctorName === "string" &&
          (ctorName === "$er" || (ctorName.length > 4 && ctorName.indexOf("$er$") === 0))
        ) {
          const ekeys = ownKeys(obj);
          if (ekeys.length === 1 && ekeys[0] === "_0") {
            return { kind: "errbox", err: obj._0 };
          }
        }
      }
      return null;
    }

    const keys = ownKeys(obj);
    const n = keys.length;
    if (n === 0) return null;

    // 1. HostBox: `{ $v, $b, $d }`
    if (
      n === 3 &&
      hasOwn.call(obj, "$v") &&
      hasOwn.call(obj, "$b") &&
      hasOwn.call(obj, "$d") &&
      typeof obj.$b === "number"
    ) {
      return { kind: "hostbox", val: obj.$v, borrows: obj.$b, drop: obj.$d };
    }

    // 2. Fat Slice: `{ $b, $o, $l, ($s?) }`
    if (hasOwn.call(obj, "$b") && hasOwn.call(obj, "$o") && hasOwn.call(obj, "$l")) {
      if (isNonNegInt(obj.$l) && typeof obj.$o === "number" && Number.isFinite(obj.$o)) {
        let allSlice = true;
        for (let i = 0; i < n; i++) {
          if (!isSliceKey(keys[i])) {
            allSlice = false;
            break;
          }
        }
        if (allSlice) {
          return {
            kind: "slice",
            buf: obj.$b,
            off: obj.$o,
            len: obj.$l,
            scale: hasOwn.call(obj, "$s") ? obj.$s : undefined,
          };
        }
      }
    }

    // 3. Slot / Pointer: `{ $b, $o, ... }` (without `$l`)
    if (hasOwn.call(obj, "$b") && hasOwn.call(obj, "$o") && !hasOwn.call(obj, "$l")) {
      if (typeof obj.$o === "number" || typeof obj.$o === "string") {
        let allSlot = true;
        for (let i = 0; i < n; i++) {
          if (!isSlotKey(keys[i])) {
            allSlot = false;
            break;
          }
        }
        if (allSlot) {
          return { kind: "slot", obj: obj };
        }
      }
    }

    // 4. Fat dyn pointer / unsized tail pointer: `{ $p, $m }`
    if (n === 2 && hasOwn.call(obj, "$p") && hasOwn.call(obj, "$m")) {
      const m = obj.$m;
      if (
        isArray(m) &&
        m.length >= 3 &&
        (m[0] === null || m[0] === undefined || typeof m[0] === "function") &&
        isNonNegInt(m[1]) &&
        isNonNegInt(m[2])
      ) {
        return { kind: "dyn", ptr: obj.$p, meta: m };
      }
      if (isNonNegInt(m)) {
        return { kind: "tail", ptr: obj.$p, len: m };
      }
    }

    // 5. Tagged Rust Enum: `{ TAG: string | number, ... }`
    if (hasOwn.call(obj, "TAG")) {
      const tag = obj.TAG;
      if ((typeof tag === "string" && tag.length > 0) || (typeof tag === "number" && Number.isFinite(tag))) {
        const payloadKeys = [];
        for (let i = 0; i < n; i++) {
          if (keys[i] !== "TAG") payloadKeys.push(keys[i]);
        }
        return { kind: "enum", tag: tag, keys: payloadKeys, obj: obj };
      }
    }

    // 6. Standard dev `String`: `{ vec: <StdVec<u8>> }`
    if (n === 1 && keys[0] === "vec") {
      const sv = matchStdVec(obj.vec);
      if (sv !== null) {
        if (sv.len === 0) {
          return { kind: "std_string", vec: sv, preview: { text: "", truncated: false } };
        }
        if (
          sv.buf !== null &&
          (isUint8Array(sv.buf) || isArray(sv.buf)) &&
          sv.off >= 0 &&
          sv.off + sv.len <= sv.buf.length
        ) {
          const decoded = decodeUtf8From(
            function(idx) {
              return sv.buf[sv.off + idx];
            },
            sv.len,
            MAX_STR_PREVIEW * 4,
            false,
          );
          if (decoded !== null) {
            return { kind: "std_string", vec: sv, preview: decoded };
          }
        }
      }
    }

    // 7. Standard dev `Vec<T>`: `{ buf: { inner: { ptr, cap, alloc? }, _marker? }, len }`
    const stdVec = matchStdVec(obj);
    if (stdVec !== null) {
      return {
        kind: "std_vec",
        buf: stdVec.buf,
        off: stdVec.off,
        len: stdVec.len,
        cap: stdVec.cap,
      };
    }

    // 8. NativeVec: `{ buf: Array | TypedArray, len }`
    if (n === 2 && hasOwn.call(obj, "buf") && hasOwn.call(obj, "len")) {
      const buf = obj.buf;
      const len = obj.len;
      if ((isArray(buf) || (isView(buf) && typedArrayName(buf) !== null)) && isNonNegInt(len) && len <= buf.length) {
        return { kind: "native_vec", buf: buf, len: len };
      }
    }

    // 9. NativeString: `{ s: <byte-str>, cap }`
    if (n === 2 && hasOwn.call(obj, "s") && hasOwn.call(obj, "cap")) {
      const s = obj.s;
      const cap = obj.cap;
      if (typeof s === "string" && isNonNegInt(cap) && cap >= s.length) {
        const decoded = decodeByteStr(s, MAX_STR_PREVIEW * 4);
        if (decoded !== null) {
          return { kind: "native_string", s: s, cap: cap, preview: decoded };
        }
      }
    }

    return null;
  }

  function formatPrimitive(v) {
    if (v === undefined) return span(STYLE_MUTED, "undefined");
    if (v === null) return span(STYLE_MUTED, "null");
    const t = typeof v;
    if (t === "boolean") return span(STYLE_NUM, v ? "true" : "false");
    if (t === "number") return span(STYLE_NUM, Object.is(v, -0) ? "-0" : String(v));
    if (t === "bigint") return span(STYLE_NUM, v.toString() + "n");
    if (t === "string") return span(STYLE_STR, quoteRustString(v, 40));
    if (t === "symbol") return span(STYLE_MUTED, String(v));
    if (t === "function") return span(STYLE_MUTED, v.name ? "fn " + v.name : "fn()");
    return span(STYLE_MUTED, String(v));
  }

  function compactSummary(info) {
    if (info.kind === "enum") {
      const label = typeof info.tag === "string" ? info.tag : "Enum#" + info.tag;
      return span(STYLE_TYPE, info.keys.length > 0 ? label + "(...)" : label);
    }
    if (info.kind === "errbox") return span(STYLE_TYPE, "Err(...)");
    if (info.kind === "hostbox") {
      return span(STYLE_TYPE, info.borrows === -2 ? "HostBox(<dropped>)" : "HostBox(...)");
    }
    if (info.kind === "slice") {
      const tn = isView(info.buf) ? typedArrayName(info.buf) : null;
      return span(STYLE_TYPE, tn !== null ? "&[" + tn + "; " + info.len + "]" : "&[" + info.len + "]");
    }
    if (info.kind === "slot") return span(STYLE_TYPE, "&...");
    if (info.kind === "dyn") {
      return span(STYLE_TYPE, "&dyn Trait (size=" + info.meta[1] + ", align=" + info.meta[2] + ")");
    }
    if (info.kind === "tail") return span(STYLE_TYPE, "&<unsized> (tail_len=" + info.len + ")");
    if (info.kind === "native_vec" || info.kind === "std_vec") {
      const tn = info.buf !== null && isView(info.buf) ? typedArrayName(info.buf) : null;
      return span(STYLE_TYPE, (tn !== null ? "Vec<" + tn + ">" : "Vec") + "[" + info.len + "]");
    }
    if (info.kind === "native_string" || info.kind === "std_string") {
      return span(STYLE_TYPE, "String(" + quoteRustString(info.preview.text, 24) + ")");
    }
    return span(STYLE_MUTED, "{...}");
  }

  function formatInline(v, depth, seen) {
    if (v === null || (typeof v !== "object" && typeof v !== "function")) {
      return formatPrimitive(v);
    }
    if (typeof v === "function") return formatPrimitive(v);
    if (seen.indexOf(v) !== -1) return span(STYLE_MUTED, "<circular>");

    const info = classify(v);
    if (depth >= MAX_INLINE_DEPTH) {
      if (info !== null) return compactSummary(info);
      if (isArray(v)) return span(STYLE_MUTED, "[" + v.length + "]");
      if (isView(v)) {
        const tn = typedArrayName(v);
        return span(STYLE_MUTED, tn !== null ? tn + "[" + v.length + "]" : "View(" + v.byteLength + ")");
      }
      return span(STYLE_MUTED, "{...}");
    }

    seen.push(v);
    try {
      if (info !== null) {
        return renderHeaderForInfo(info, depth + 1, seen);
      }
      if (isArray(v)) {
        const parts = ["span", STYLE_EMPTY, "["];
        const lim = v.length < MAX_INLINE_ELEMS ? v.length : MAX_INLINE_ELEMS;
        for (let i = 0; i < lim; i++) {
          if (i > 0) parts.push(", ");
          parts.push(formatInline(v[i], depth + 1, seen));
        }
        if (v.length > lim) parts.push(span(STYLE_MUTED, ", ... (" + (v.length - lim) + " more)"));
        parts.push("]");
        return parts;
      }
      if (isView(v)) {
        const tn = typedArrayName(v);
        if (tn !== null) {
          const parts = ["span", STYLE_EMPTY, span(STYLE_TYPE, tn + "[" + v.length + "]"), " ["];
          const lim = v.length < MAX_INLINE_ELEMS ? v.length : MAX_INLINE_ELEMS;
          for (let i = 0; i < lim; i++) {
            if (i > 0) parts.push(", ");
            parts.push(formatPrimitive(v[i]));
          }
          if (v.length > lim) parts.push(span(STYLE_MUTED, ", ..."));
          parts.push("]");
          return parts;
        }
        return span(STYLE_MUTED, "DataView(" + v.byteLength + ")");
      }
      if (isPlainObject(v)) {
        const ks = ownKeys(v);
        if (ks.length === 0) return span(STYLE_EMPTY, "{}");
        const parts = ["span", STYLE_EMPTY, "{ "];
        const lim = ks.length < MAX_INLINE_FIELDS ? ks.length : MAX_INLINE_FIELDS;
        for (let i = 0; i < lim; i++) {
          if (i > 0) parts.push(", ");
          parts.push(span(STYLE_KEY, ks[i] + ": "));
          parts.push(formatInline(v[ks[i]], depth + 1, seen));
        }
        if (ks.length > lim) parts.push(span(STYLE_MUTED, ", ..."));
        parts.push(" }");
        return parts;
      }
      if (v instanceof Date) return span(STYLE_MUTED, "Date(" + v.toISOString() + ")");
      if (v instanceof RegExp) return span(STYLE_STR, String(v));
      if (v instanceof Error) return span(STYLE_MUTED, v.name + ": " + v.message);
      if (typeof Map === "function" && v instanceof Map) return span(STYLE_MUTED, "Map(" + v.size + ")");
      if (typeof Set === "function" && v instanceof Set) return span(STYLE_MUTED, "Set(" + v.size + ")");
      return span(STYLE_MUTED, "{...}");
    } finally {
      seen.pop();
    }
  }

  function renderSeqPreview(buf, off, len, depth, seen) {
    const parts = ["span", STYLE_EMPTY, "["];
    const lim = len < MAX_INLINE_ELEMS ? len : MAX_INLINE_ELEMS;
    for (let i = 0; i < lim; i++) {
      if (i > 0) parts.push(", ");
      parts.push(formatInline(buf[off + i], depth, seen));
    }
    if (len > lim) parts.push(span(STYLE_MUTED, ", ... (" + (len - lim) + " more)"));
    parts.push("]");
    return parts;
  }

  function trySliceUtf8Preview(buf, off, len, maxBytes) {
    if (len <= 0 || !isUint8Array(buf)) return null;
    if (off < 0 || off + len > buf.length) return null;
    return decodeUtf8From(
      function(idx) {
        return buf[off + idx];
      },
      len,
      maxBytes,
      true,
    );
  }

  function formatBorrowStatus(borrows) {
    if (borrows === -2) return "dropped";
    if (borrows === -1) return "mut";
    return String(borrows);
  }

  function renderHeaderForInfo(info, depth, seen) {
    if (info.kind === "hostbox") {
      if (info.borrows === -2) {
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, "HostBox"), "(", span(STYLE_MUTED, "<dropped>"), ")"];
      }
      return [
        "span",
        STYLE_EMPTY,
        span(STYLE_TYPE, "HostBox"),
        "(",
        formatInline(info.val, depth, seen),
        ", ",
        span(STYLE_KEY, "borrows="),
        span(STYLE_NUM, formatBorrowStatus(info.borrows)),
        ")",
      ];
    }

    if (info.kind === "errbox") {
      return ["span", STYLE_EMPTY, span(STYLE_TYPE, "Err"), "(", formatInline(info.err, depth, seen), ")"];
    }

    if (info.kind === "dyn") {
      return [
        "span",
        STYLE_EMPTY,
        span(STYLE_TYPE, "&dyn Trait"),
        " ",
        span(STYLE_MUTED, "(size=" + info.meta[1] + ", align=" + info.meta[2] + ")"),
      ];
    }

    if (info.kind === "tail") {
      return [
        "span",
        STYLE_EMPTY,
        span(STYLE_TYPE, "&<unsized>"),
        " ",
        span(STYLE_MUTED, "(tail_len=" + info.len + ")"),
      ];
    }

    if (info.kind === "slice") {
      const buf = info.buf;
      const off = info.off;
      const len = info.len;
      if (typeof buf === "number") {
        const tag = len === 0 && buf > 0 && buf < 4096 ? "dangling" : "addr=0x" + (buf >>> 0).toString(16);
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, "&[" + len + "]"), " ", span(STYLE_MUTED, "(" + tag + ")")];
      }
      const tn = isView(buf) ? typedArrayName(buf) : null;
      const head = tn !== null ? "&[" + tn + "; " + len + "]" : "&[" + len + "]";
      if (info.scale !== undefined) {
        return [
          "span",
          STYLE_EMPTY,
          span(STYLE_TYPE, head),
          " ",
          span(STYLE_MUTED, "(scale=" + info.scale + ")"),
        ];
      }
      const utf8 = trySliceUtf8Preview(buf, off, len, MAX_STR_PREVIEW * 4);
      if (utf8 !== null) {
        const quoted = quoteRustString(utf8.text, MAX_STR_PREVIEW);
        const suffix = utf8.truncated && quoted.indexOf("...") === -1 ? quoted.slice(0, -1) + "...\"" : quoted;
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, head), " ", span(STYLE_STR, suffix)];
      }
      if ((isArray(buf) || tn !== null) && off >= 0 && off + len <= buf.length) {
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, head), " ", renderSeqPreview(buf, off, len, depth, seen)];
      }
      return ["span", STYLE_EMPTY, span(STYLE_TYPE, head)];
    }

    if (info.kind === "slot") {
      const slot = info.obj;
      if (hasOwn.call(slot, "$s") && typeof slot.$s === "number") {
        return [
          "span",
          STYLE_EMPTY,
          span(STYLE_TYPE, "*const u8"),
          " ",
          span(STYLE_MUTED, "(byteOff=" + slot.$o + ", scale=" + slot.$s + ")"),
        ];
      }
      if (hasOwn.call(slot, "$w") && typeof slot.$w === "number") {
        const parts = ["span", STYLE_EMPTY, span(STYLE_TYPE, "&[; " + slot.$w + "]")];
        if (
          (isArray(slot.$b) || (isView(slot.$b) && typedArrayName(slot.$b) !== null)) &&
          typeof slot.$o === "number" &&
          slot.$o >= 0 &&
          slot.$o + slot.$w <= slot.$b.length
        ) {
          parts.push(" ");
          parts.push(renderSeqPreview(slot.$b, slot.$o, slot.$w, depth, seen));
        }
        return parts;
      }
      if (slot.$b === undefined) {
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, "*ptr"), " ", span(STYLE_MUTED, "(no provenance)")];
      }
      if (typeof slot.$b === "number") {
        return [
          "span",
          STYLE_EMPTY,
          span(STYLE_TYPE, "*ptr"),
          " ",
          span(STYLE_MUTED, "(addr=0x" + (slot.$b >>> 0).toString(16) + ")"),
        ];
      }
      if (isArray(slot.$b) && slot.$b.length === 0) {
        return span(STYLE_TYPE, "NonNull::dangling()");
      }
      const target = readSlotTarget(slot);
      if (!target.ok) {
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, "*ptr"), " ", span(STYLE_MUTED, "[off=" + slot.$o + "]")];
      }
      const parts = ["span", STYLE_EMPTY, span(STYLE_TYPE, "&"), formatInline(target.value, depth, seen)];
      if (typeof slot.$o === "number" && slot.$o !== 0) {
        parts.push(" ");
        parts.push(span(STYLE_MUTED, "[+" + slot.$o + "]"));
      }
      return parts;
    }

    if (info.kind === "enum") {
      const label = typeof info.tag === "string" ? info.tag : "Enum#" + info.tag;
      const ks = info.keys;
      if (ks.length === 0) {
        return span(STYLE_TYPE, label);
      }
      if (isTupleKeySet(ks)) {
        const parts = ["span", STYLE_EMPTY, span(STYLE_TYPE, label), "("];
        const lim = ks.length < MAX_INLINE_FIELDS ? ks.length : MAX_INLINE_FIELDS;
        for (let i = 0; i < lim; i++) {
          if (i > 0) parts.push(", ");
          parts.push(formatInline(info.obj[ks[i]], depth, seen));
        }
        if (ks.length > lim) parts.push(span(STYLE_MUTED, ", ..."));
        parts.push(")");
        return parts;
      }
      const parts = ["span", STYLE_EMPTY, span(STYLE_TYPE, label), " { "];
      const lim = ks.length < MAX_INLINE_FIELDS ? ks.length : MAX_INLINE_FIELDS;
      for (let i = 0; i < lim; i++) {
        if (i > 0) parts.push(", ");
        parts.push(span(STYLE_KEY, ks[i] + ": "));
        parts.push(formatInline(info.obj[ks[i]], depth, seen));
      }
      if (ks.length > lim) parts.push(span(STYLE_MUTED, ", ..."));
      parts.push(" }");
      return parts;
    }

    if (info.kind === "native_string" || info.kind === "std_string") {
      const quoted = quoteRustString(info.preview.text, MAX_STR_PREVIEW);
      const suffix = info.preview.truncated && quoted.indexOf("...") === -1 ? quoted.slice(0, -1) + "...\"" : quoted;
      return ["span", STYLE_EMPTY, span(STYLE_TYPE, "String"), "(", span(STYLE_STR, suffix), ")"];
    }

    if (info.kind === "native_vec" || info.kind === "std_vec") {
      const buf = info.buf;
      const off = info.kind === "std_vec" ? info.off : 0;
      const len = info.len;
      const tn = buf !== null && isView(buf) ? typedArrayName(buf) : null;
      const head = (tn !== null ? "Vec<" + tn + ">" : "Vec") + "[" + len + "]";
      if (len === 0 || buf === null) {
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, head), " []"];
      }
      const utf8 = trySliceUtf8Preview(buf, off, len, MAX_STR_PREVIEW * 4);
      if (utf8 !== null) {
        const quoted = quoteRustString(utf8.text, MAX_STR_PREVIEW);
        const suffix = utf8.truncated && quoted.indexOf("...") === -1 ? quoted.slice(0, -1) + "...\"" : quoted;
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, head), " ", span(STYLE_STR, suffix)];
      }
      if ((isArray(buf) || tn !== null) && off >= 0 && off + len <= buf.length) {
        return ["span", STYLE_EMPTY, span(STYLE_TYPE, head), " ", renderSeqPreview(buf, off, len, depth, seen)];
      }
      return ["span", STYLE_EMPTY, span(STYLE_TYPE, head)];
    }

    return null;
  }

  function bodyItem(label, val, cfg) {
    const child =
      val !== null && (typeof val === "object" || typeof val === "function")
        ? ["object", { object: val, config: cfg }]
        : formatPrimitive(val);
    return ["li", STYLE_EMPTY, span(STYLE_KEY, label + ": "), child];
  }

  function bodyTextItem(label, styleObj, text) {
    return ["li", STYLE_EMPTY, span(STYLE_KEY, label + ": "), span(styleObj, text)];
  }

  function appendSeqBodyItems(items, buf, off, len, cfg) {
    if (buf === null || typeof buf !== "object") return;
    if (!isArray(buf) && !(isView(buf) && typedArrayName(buf) !== null)) return;
    if (off < 0 || off + len > buf.length) return;
    const lim = len < MAX_BODY_ELEMS ? len : MAX_BODY_ELEMS;
    for (let i = 0; i < lim; i++) {
      items.push(bodyItem("[" + i + "]", buf[off + i], cfg));
    }
    if (len > lim) {
      items.push(["li", STYLE_MUTED, "... (" + (len - lim) + " more)"]);
    }
  }

  const formatter = {
    header: function(obj, config) {
      try {
        const depth = getConfigDepth(config);
        if (depth > MAX_CONFIG_DEPTH) return null;
        const info = classify(obj);
        if (info === null) return null;
        return renderHeaderForInfo(info, 0, [obj]);
      } catch (_e) {
        return null;
      }
    },

    hasBody: function(obj, config) {
      try {
        const depth = getConfigDepth(config);
        if (depth >= MAX_CONFIG_DEPTH) return false;
        const info = classify(obj);
        if (info === null) return false;
        if (info.kind === "enum") return info.keys.length > 0;
        return true;
      } catch (_e) {
        return false;
      }
    },

    body: function(obj, config) {
      try {
        const depth = getConfigDepth(config);
        if (depth >= MAX_CONFIG_DEPTH) return null;
        const info = classify(obj);
        if (info === null) return null;
        const cfg = nextConfig(depth);
        const list = ["ol", STYLE_LIST];

        if (info.kind === "hostbox") {
          if (info.borrows === -2) {
            list.push(bodyTextItem("value", STYLE_MUTED, "<dropped>"));
          } else {
            list.push(bodyItem("value", info.val, cfg));
          }
          list.push(bodyTextItem("borrows", STYLE_NUM, formatBorrowStatus(info.borrows)));
          list.push(bodyTextItem("has_drop", STYLE_NUM, typeof info.drop === "function" ? "true" : "false"));
          if (typeof info.drop === "function") {
            list.push(bodyItem("drop", info.drop, cfg));
          }
          return list;
        }

        if (info.kind === "errbox") {
          list.push(bodyItem("_0", info.err, cfg));
          return list;
        }

        if (info.kind === "dyn") {
          list.push(bodyItem("data", info.ptr, cfg));
          list.push(bodyItem("size", info.meta[1], cfg));
          list.push(bodyItem("align", info.meta[2], cfg));
          list.push(bodyTextItem("has_drop", STYLE_NUM, typeof info.meta[0] === "function" ? "true" : "false"));
          list.push(bodyItem("methods", info.meta.length - 3, cfg));
          return list;
        }

        if (info.kind === "tail") {
          list.push(bodyItem("data", info.ptr, cfg));
          list.push(bodyItem("tail_len", info.len, cfg));
          return list;
        }

        if (info.kind === "slice") {
          list.push(bodyItem("len", info.len, cfg));
          list.push(bodyItem("offset", info.off, cfg));
          if (info.scale !== undefined) {
            list.push(bodyItem("scale", info.scale, cfg));
          }
          const utf8 = trySliceUtf8Preview(info.buf, info.off, info.len, MAX_STR_BODY);
          if (utf8 !== null) {
            const quoted = quoteRustString(utf8.text, MAX_STR_BODY);
            const suffix = utf8.truncated && quoted.indexOf("...") === -1 ? quoted.slice(0, -1) + "...\"" : quoted;
            list.push(bodyTextItem("utf8", STYLE_STR, suffix));
          }
          appendSeqBodyItems(list, info.buf, info.off, info.len, cfg);
          return list;
        }

        if (info.kind === "slot") {
          const slot = info.obj;
          const target = readSlotTarget(slot);
          if (target.ok) {
            list.push(bodyItem("pointee", target.value, cfg));
          } else {
            list.push(bodyTextItem("pointee", STYLE_MUTED, "<unavailable>"));
          }
          list.push(bodyItem("offset", slot.$o, cfg));
          if (hasOwn.call(slot, "$bo")) list.push(bodyItem("byteOffset", slot.$bo, cfg));
          if (hasOwn.call(slot, "$s")) list.push(bodyItem("scale", slot.$s, cfg));
          if (hasOwn.call(slot, "$w")) list.push(bodyItem("window", slot.$w, cfg));
          if (hasOwn.call(slot, "$es") && slot.$es !== undefined) list.push(bodyItem("elemSize", slot.$es, cfg));
          if (hasOwn.call(slot, "$sk")) list.push(bodyItem("scalarKind", slot.$sk, cfg));
          if (hasOwn.call(slot, "$f")) list.push(bodyTextItem("ownedField", STYLE_NUM, "true"));
          if (slot.$b !== null && typeof slot.$b === "object") {
            list.push(bodyItem("buffer", slot.$b, cfg));
          }
          return list;
        }

        if (info.kind === "enum") {
          for (let i = 0; i < info.keys.length; i++) {
            const k = info.keys[i];
            list.push(bodyItem(k, info.obj[k], cfg));
          }
          return list;
        }

        if (info.kind === "native_string") {
          const full = decodeByteStr(info.s, MAX_STR_BODY);
          const text = full !== null ? full.text : info.preview.text;
          const trunc = full !== null ? full.truncated : info.preview.truncated;
          const quoted = quoteRustString(text, MAX_STR_BODY);
          const suffix = trunc && quoted.indexOf("...") === -1 ? quoted.slice(0, -1) + "...\"" : quoted;
          list.push(bodyTextItem("value", STYLE_STR, suffix));
          list.push(bodyItem("len", info.s.length, cfg));
          list.push(bodyItem("cap", info.cap, cfg));
          return list;
        }

        if (info.kind === "std_string") {
          const sv = info.vec;
          let full = info.preview;
          if (sv.len > 0 && sv.buf !== null && sv.off >= 0 && sv.off + sv.len <= sv.buf.length) {
            const decoded = decodeUtf8From(
              function(idx) {
                return sv.buf[sv.off + idx];
              },
              sv.len,
              MAX_STR_BODY,
              false,
            );
            if (decoded !== null) full = decoded;
          }
          const quoted = quoteRustString(full.text, MAX_STR_BODY);
          const suffix = full.truncated && quoted.indexOf("...") === -1 ? quoted.slice(0, -1) + "...\"" : quoted;
          list.push(bodyTextItem("value", STYLE_STR, suffix));
          list.push(bodyItem("len", sv.len, cfg));
          list.push(bodyItem("cap", sv.cap, cfg));
          return list;
        }

        if (info.kind === "native_vec" || info.kind === "std_vec") {
          const off = info.kind === "std_vec" ? info.off : 0;
          const cap = info.kind === "std_vec" ? info.cap : info.buf.length;
          list.push(bodyItem("len", info.len, cfg));
          list.push(bodyItem("cap", cap, cfg));
          const utf8 = trySliceUtf8Preview(info.buf, off, info.len, MAX_STR_BODY);
          if (utf8 !== null) {
            const quoted = quoteRustString(utf8.text, MAX_STR_BODY);
            const suffix = utf8.truncated && quoted.indexOf("...") === -1 ? quoted.slice(0, -1) + "...\"" : quoted;
            list.push(bodyTextItem("utf8", STYLE_STR, suffix));
          }
          appendSeqBodyItems(list, info.buf, off, info.len, cfg);
          return list;
        }

        return null;
      } catch (_e) {
        return null;
      }
    },
  };

  try {
    Object.defineProperty(formatter, TAG_SYM, {
      value: true,
      enumerable: false,
      configurable: false,
      writable: false,
    });
  } catch (_e) {}

  const install = function(target) {
    const g =
      target !== undefined
        ? target
        : typeof globalThis === "object" && globalThis !== null
          ? globalThis
          : null;
    if (g === null || typeof g !== "object") return formatter;
    try {
      let list = hasOwn.call(g, "devtoolsFormatters") ? g.devtoolsFormatters : undefined;
      if (!isArray(list)) {
        list = [];
        g.devtoolsFormatters = list;
      }
      for (let i = 0; i < list.length; i++) {
        const entry = list[i];
        if (
          entry !== null &&
          typeof entry === "object" &&
          hasOwn.call(entry, TAG_SYM) &&
          entry[TAG_SYM] === true
        ) {
          return entry;
        }
      }
      list.push(formatter);
    } catch (_e) {}
    return formatter;
  };

  install();
  return install;
})();
