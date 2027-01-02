// Aliasing scalar views over buffers whose elements really are bytes. Numeric properties on the
// view are accessors, so the compiler's ordinary `p.buf[p.off]` load/store spelling continues to
// work while every read and write observes the original byte buffer. Views are cached per source
// buffer, scalar kind and phase (the byte offset modulo the scalar's width), preserving pointer
// identity for repeated casts.
globalThis.__rt._scalar_views = null;
globalThis.__rt._scalar_view_of = null;

globalThis.__rt._scalar_parts = (kind) =>
  typeof kind === "string" && Object.prototype.hasOwnProperty.call(_SCALAR_PARTS, kind)
    ? _SCALAR_PARTS[kind]
    : null;
const _SCALAR_PARTS = {
  bool: { kind: "b", bits: 8, size: 1 },
  u16: { kind: "u", bits: 16, size: 2 },
  i16: { kind: "i", bits: 16, size: 2 },
  u32: { kind: "u", bits: 32, size: 4 },
  i32: { kind: "i", bits: 32, size: 4 },
  f32: { kind: "f", bits: 32, size: 4 },
  u64: { kind: "u", bits: 64, size: 8 },
  i64: { kind: "i", bits: 64, size: 8 },
  f64: { kind: "f", bits: 64, size: 8 },
  u128: { kind: "u", bits: 128, size: 16 },
  i128: { kind: "i", bits: 128, size: 16 },
};

globalThis.__rt._scalar_load = (buf, off, parts) => {
  if (parts.kind === "b") {
    return (buf[off] & 255) !== 0;
  }
  if (parts.kind === "f") {
    const dv = _sbuf_r || (_sbuf_r = new DataView(new ArrayBuffer(8)));
    for (let i = 0; i < parts.size; i++) dv.setUint8(i, buf[off + i] & 255);
    return parts.bits === 32 ? dv.getFloat32(0, true) : dv.getFloat64(0, true);
  }
  if (parts.bits === 16) {
    const raw = (buf[off] & 255) | ((buf[off + 1] & 255) << 8);
    return parts.kind === "i" ? (raw << 16) >> 16 : raw;
  }
  if (parts.bits === 32) {
    const raw = (buf[off] & 255) | ((buf[off + 1] & 255) << 8) | ((buf[off + 2] & 255) << 16) | ((buf[off + 3] & 255) << 24);
    return parts.kind === "i" ? raw : raw >>> 0;
  }
  if (parts.bits === 64) {
    if (_sc_big32 === null) _sc_big32 = BigInt(32);
    const lo = ((buf[off] & 255) | ((buf[off + 1] & 255) << 8) | ((buf[off + 2] & 255) << 16) | ((buf[off + 3] & 255) << 24)) >>> 0;
    const hi = ((buf[off + 4] & 255) | ((buf[off + 5] & 255) << 8) | ((buf[off + 6] & 255) << 16) | ((buf[off + 7] & 255) << 24)) >>> 0;
    const raw = BigInt(lo) | (BigInt(hi) << _sc_big32);
    return parts.kind === "i" ? BigInt.asIntN(64, raw) : raw;
  }
  let raw = BigInt("0");
  for (let i = 0; i < parts.size; i++) {
    raw |= BigInt(buf[off + i] & 255) << BigInt(8 * i);
  }
  return parts.kind === "i" ? BigInt.asIntN(parts.bits, raw) : raw;
};
let _sbuf_r = null;
let _sc_big32 = null;

globalThis.__rt._scalar_store = (buf, off, parts, value) => {
  if (parts.kind === "b") {
    buf[off] = value ? 1 : 0;
    return;
  }
  if (parts.kind === "f") {
    const dv = _sbuf_w || (_sbuf_w = new DataView(new ArrayBuffer(8)));
    if (parts.bits === 32) dv.setFloat32(0, value, true);
    else dv.setFloat64(0, value, true);
    for (let i = 0; i < parts.size; i++) buf[off + i] = dv.getUint8(i);
    return;
  }
  if (parts.bits === 16) {
    const raw = value & 65535;
    buf[off] = raw & 255;
    buf[off + 1] = (raw >>> 8) & 255;
    return;
  }
  if (parts.bits === 32) {
    const raw = value >>> 0;
    buf[off] = raw & 255;
    buf[off + 1] = (raw >>> 8) & 255;
    buf[off + 2] = (raw >>> 16) & 255;
    buf[off + 3] = (raw >>> 24) & 255;
    return;
  }
  if (parts.bits === 64) {
    if (_st_big32 === null) _st_big32 = BigInt(32);
    const raw = BigInt.asUintN(64, BigInt(value));
    const lo = Number(BigInt.asUintN(32, raw));
    const hi = Number(raw >> _st_big32);
    buf[off] = lo & 255;
    buf[off + 1] = (lo >>> 8) & 255;
    buf[off + 2] = (lo >>> 16) & 255;
    buf[off + 3] = (lo >>> 24) & 255;
    buf[off + 4] = hi & 255;
    buf[off + 5] = (hi >>> 8) & 255;
    buf[off + 6] = (hi >>> 16) & 255;
    buf[off + 7] = (hi >>> 24) & 255;
    return;
  }
  let raw = BigInt.asUintN(parts.bits, BigInt(value));
  for (let i = 0; i < parts.size; i++) {
    buf[off + i] = Number((raw >> BigInt(8 * i)) & BigInt("255"));
  }
};
let _sbuf_w = null;
let _st_big32 = null;

globalThis.__rt._is_le = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

globalThis.__rt._pod_ta_ctor = (kind) => {
  switch (kind) {
    case "u8": return Uint8Array;
    case "i8": return Int8Array;
    case "u16": return Uint16Array;
    case "i16": return Int16Array;
    case "u32": return Uint32Array;
    case "i32": return Int32Array;
    case "f32": return Float32Array;
    case "f64": return Float64Array;
    default: return null;
  }
};

// Lightweight O(1) DataView-backed Proxy for unaligned or 64/128-bit scalar views over an
// ArrayBuffer-backed TypedArray. Shares the underlying ArrayBuffer for both reads and writes
// using ES2018-safe 32-bit word pairs for BigInt widths.
globalThis.__rt._dv_view = (buf, size, kind, parts, phase) => {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const len = Math.floor((buf.byteLength - phase) / size);
  let dvBig32 = null;
  const readAt = (at) => {
    if (parts.kind === "b") {
      return dv.getUint8(at) !== 0;
    }
    if (parts.kind === "f") {
      return parts.bits === 32 ? dv.getFloat32(at, true) : dv.getFloat64(at, true);
    }
    if (parts.bits === 16) return parts.kind === "i" ? dv.getInt16(at, true) : dv.getUint16(at, true);
    if (parts.bits === 32) return parts.kind === "i" ? dv.getInt32(at, true) : dv.getUint32(at, true);
    if (parts.bits === 64) {
      if (dvBig32 === null) dvBig32 = BigInt(32);
      const lo = dv.getUint32(at, true);
      const hi = parts.kind === "i" ? dv.getInt32(at + 4, true) : dv.getUint32(at + 4, true);
      return BigInt(lo) | (BigInt(hi) << dvBig32);
    }
    const words = parts.bits / 32;
    let out = BigInt(dv.getUint32(at, true));
    for (let w = 1; w < words; w++) {
      const word = parts.kind === "i" && w + 1 === words
        ? dv.getInt32(at + w * 4, true)
        : dv.getUint32(at + w * 4, true);
      out |= BigInt(word) << BigInt(w * 32);
    }
    return out;
  };
  const writeAt = (at, value) => {
    if (parts.kind === "b") {
      dv.setUint8(at, value ? 1 : 0);
      return;
    }
    if (parts.kind === "f") {
      if (parts.bits === 32) dv.setFloat32(at, value, true);
      else dv.setFloat64(at, value, true);
      return;
    }
    if (parts.bits === 16) {
      if (parts.kind === "i") dv.setInt16(at, value, true);
      else dv.setUint16(at, value, true);
      return;
    }
    if (parts.bits === 32) {
      if (parts.kind === "i") dv.setInt32(at, value, true);
      else dv.setUint32(at, value, true);
      return;
    }
    if (parts.bits === 64) {
      if (dvBig32 === null) dvBig32 = BigInt(32);
      const raw = BigInt.asUintN(64, BigInt(value));
      dv.setUint32(at, Number(BigInt.asUintN(32, raw)), true);
      dv.setUint32(at + 4, Number(raw >> dvBig32), true);
      return;
    }
    const raw = BigInt.asUintN(parts.bits, BigInt(value));
    const words = parts.bits / 32;
    for (let w = 0; w < words; w++) {
      dv.setUint32(at + w * 4, Number(BigInt.asUintN(32, raw >> BigInt(w * 32))), true);
    }
  };
  const parseIdx = globalThis.__rt._parse_idx;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  return new Proxy([], {
    get(_t, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === "length") return len;
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          if (idx >= len) return undefined;
          return readAt(idx * size + phase);
        }
      }
      return Reflect.get(_t, prop, receiver);
    },
    set(_t, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          if (idx >= len) return true;
          writeAt(idx * size + phase, value);
          return true;
        }
      }
      return Reflect.set(_t, prop, value, receiver);
    },
    has(_t, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return idx < len;
        }
      }
      return Reflect.has(_t, prop);
    },
  });
};

// A byte offset that is not a multiple of the width is as good a place for a scalar as any other:
// `read_unaligned`, and the first and last words of `<[u8]>::is_ascii`, read one there. Its view
// is the one whose element `i` starts at byte `i * size + phase`, so an unaligned pointer is an
// element too, and the strict offset (`off + n`) moves it by whole scalars in the same view.
globalThis.__rt._arr_scalar_proxy = (src, size, parts, phase) => {
  const parseIdx = globalThis.__rt._parse_idx;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  const is32Int = size === 4 && parts.kind !== "f";
  const isUnsigned = parts.kind === "u";
  return new Proxy([], {
    get(t, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === "length") return Math.floor((src.length - phase) / size);
      if (typeof prop === "string" && prop.length > 0 && prop.charCodeAt(0) <= 57) {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const at = idx * size + phase;
          if (at + size <= src.length) {
            if (is32Int) {
              const raw =
                (src[at] & 255) |
                ((src[at + 1] & 255) << 8) |
                ((src[at + 2] & 255) << 16) |
                ((src[at + 3] & 255) << 24);
              return isUnsigned ? raw >>> 0 : raw;
            }
            return globalThis.__rt._scalar_load(src, at, parts);
          }
          return undefined;
        }
      }
      return Reflect.get(t, prop, receiver);
    },
    set(t, prop, value, receiver) {
      if (typeof prop === "string" && prop.length > 0 && prop.charCodeAt(0) <= 57) {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const at = idx * size + phase;
          if (at + size <= src.length) {
            if (is32Int) {
              const raw = value >>> 0;
              src[at] = raw & 255;
              src[at + 1] = (raw >>> 8) & 255;
              src[at + 2] = (raw >>> 16) & 255;
              src[at + 3] = (raw >>> 24) & 255;
              return true;
            }
            globalThis.__rt._scalar_store(src, at, parts, value);
          }
          return true;
        }
      }
      return Reflect.set(t, prop, value, receiver);
    },
    has(t, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) return idx < Math.floor((src.length - phase) / size);
      }
      return Reflect.has(t, prop);
    },
    ownKeys() {
      const n = Math.max(0, Math.floor((src.length - phase) / size));
      const keys = new Array(n + 1);
      for (let i = 0; i < n; i++) keys[i] = String(i);
      keys[n] = "length";
      return keys;
    },
    getOwnPropertyDescriptor(t, prop) {
      const n = Math.max(0, Math.floor((src.length - phase) / size));
      if (prop === "length") {
        return { value: n, writable: true, enumerable: false, configurable: false };
      }
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0 && idx < n) {
          return {
            value: globalThis.__rt._scalar_load(src, idx * size + phase, parts),
            writable: true,
            enumerable: true,
            configurable: true,
          };
        }
      }
      return Reflect.getOwnPropertyDescriptor(t, prop);
    },
  });
};

function _scalar_mk_view(buf, size, kind, parts, ph) {
  if (ArrayBuffer.isView(buf) && !(buf instanceof DataView)) {
    const absOff = buf.byteOffset + ph;
    let Ctor = null;
    if (globalThis.__rt._is_le && absOff % size === 0 && buf.byteLength >= ph) {
      if (kind === "u64") {
        Ctor = typeof BigUint64Array === "function" ? BigUint64Array : null;
      } else if (kind === "i64") {
        Ctor = typeof BigInt64Array === "function" ? BigInt64Array : null;
      } else {
        Ctor = globalThis.__rt._pod_ta_ctor(kind);
      }
    }
    return Ctor !== null
      ? _tag_view(new Ctor(buf.buffer, absOff, Math.floor((buf.byteLength - ph) / size)))
      : globalThis.__rt._dv_view(buf, size, kind, parts, ph);
  }
  return globalThis.__rt._arr_scalar_proxy(buf, size, parts, ph);
}

globalThis.__rt._scalar_view = (p, size, kind) => {
  const parts = globalThis.__rt._scalar_parts(kind);
  if (parts === null || parts.size !== size || !Number.isInteger(p.$o) || p.$o < 0) {
    throw __rt.abort_error(new Error(
      "mires: byte offset " + p.$o + " cannot form a " + kind + " scalar view",
    ));
  }
  if (p.$b === null || typeof p.$b !== "object" || typeof p.$b.length !== "number") {
    throw __rt.abort_error(new Error("mires: a scalar byte view requires contiguous byte storage"));
  }
  const phase = p.$o % size;
  const blk = globalThis.__rt._blk_get(p.$b);
  if (blk !== undefined) {
    if (phase === 0) {
      if (blk.svk === kind && blk.sv !== undefined) {
        return { $b: blk.sv, $o: p.$o / size };
      }
      if (blk.svk2 === kind && blk.sv2 !== undefined) {
        return { $b: blk.sv2, $o: p.$o / size };
      }
      if (blk.svk === undefined || (blk.svk === kind && blk.sv === undefined) || blk.svk2 === undefined) {
        const view = _scalar_mk_view(p.$b, size, kind, parts, 0);
        if (globalThis.__rt._scalar_view_of === null) globalThis.__rt._scalar_view_of = new WeakMap();
        globalThis.__rt._scalar_view_of.set(view, { buf: p.$b, size, kind, phase: 0 });
        if (blk.svk === undefined || blk.svk === kind) {
          blk.svk = kind;
          blk.sv = view;
        } else {
          blk.svk2 = kind;
          blk.sv2 = view;
        }
        return { $b: view, $o: p.$o / size };
      }
    } else if (blk.svk === kind || blk.svk === undefined) {
      let svp = blk.svp;
      if (blk.svk === kind && svp !== undefined) {
        const cached = svp[phase];
        if (cached !== undefined) {
          return { $b: cached, $o: (p.$o - phase) / size };
        }
      }
      const view = _scalar_mk_view(p.$b, size, kind, parts, phase);
      if (globalThis.__rt._scalar_view_of === null) globalThis.__rt._scalar_view_of = new WeakMap();
      globalThis.__rt._scalar_view_of.set(view, { buf: p.$b, size, kind, phase });
      if (blk.svk === undefined) blk.svk = kind;
      if (svp === undefined) {
        svp = new Array(size);
        blk.svp = svp;
      }
      svp[phase] = view;
      return { $b: view, $o: (p.$o - phase) / size };
    } else if (blk.svk2 === kind || blk.svk2 === undefined) {
      let svp2 = blk.svp2;
      if (blk.svk2 === kind && svp2 !== undefined) {
        const cached = svp2[phase];
        if (cached !== undefined) {
          return { $b: cached, $o: (p.$o - phase) / size };
        }
      }
      const view = _scalar_mk_view(p.$b, size, kind, parts, phase);
      if (globalThis.__rt._scalar_view_of === null) globalThis.__rt._scalar_view_of = new WeakMap();
      globalThis.__rt._scalar_view_of.set(view, { buf: p.$b, size, kind, phase });
      if (blk.svk2 === undefined) blk.svk2 = kind;
      if (svp2 === undefined) {
        svp2 = new Array(size);
        blk.svp2 = svp2;
      }
      svp2[phase] = view;
      return { $b: view, $o: (p.$o - phase) / size };
    }
  }
  if (globalThis.__rt._scalar_views === null) globalThis.__rt._scalar_views = new WeakMap();
  if (globalThis.__rt._scalar_view_of === null) globalThis.__rt._scalar_view_of = new WeakMap();
  let views = globalThis.__rt._scalar_views.get(p.$b);
  if (views === undefined) {
    views = new Map();
    globalThis.__rt._scalar_views.set(p.$b, views);
  }
  let byPhase = views.get(kind);
  if (byPhase === undefined) {
    byPhase = new Array(size);
    views.set(kind, byPhase);
  }
  let view = byPhase[phase];
  if (view === undefined) {
    view = _scalar_mk_view(p.$b, size, kind, parts, phase);
    byPhase[phase] = view;
    globalThis.__rt._scalar_view_of.set(view, { buf: p.$b, size, kind, phase });
  }
  return { $b: view, $o: (p.$o - phase) / size };
};

// Equal-size POD pointer view (e.g. `*const semver::Identifier -> *const NonZero<u64>`).
// Reads convert `From -> To` via `readFn`; writes convert `To -> From` via `writeFn` and store
// in place via `_put` so boxed locals see the mutation.
globalThis.__rt._pod_view_of = null;
globalThis.__rt.pod_view = (p, readFn, writeFn, direct, tag, unwrapTag) => {
  if (p === null || typeof p !== "object" || p.$b === undefined || typeof p.$b === "number") return p;
  if (
    unwrapTag !== undefined &&
    globalThis.__rt._pod_view_of !== null &&
    p.$b !== null &&
    typeof p.$b === "object"
  ) {
    const pv = globalThis.__rt._pod_view_of.get(p.$b);
    if (pv !== undefined && pv.tag === unwrapTag) {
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
        const out = { $b: pv.buf, $o: p.$o };
        if (p.$l !== undefined) out.$l = p.$l;
        if (p.$pr !== undefined) out.$pr = p.$pr;
        return out;
      }
    }
  }
  if (tag === "u2b" || tag === "i2b") {
    readFn = _byte_to_bool;
    if (typeof writeFn === "function") writeFn = tag === "i2b" ? _bool_to_i8 : _bool_to_u8;
  } else if (tag === "b2u" || tag === "b2i") {
    readFn = tag === "b2i" ? _bool_to_i8 : _bool_to_u8;
    if (typeof writeFn === "function") writeFn = _byte_to_bool;
  }
  if (globalThis.__rt._pod_view_of === null) globalThis.__rt._pod_view_of = new WeakMap();
  const isFieldKey = typeof p.$o === "string" || p.$f === 1;
  const wrapSlot = (view, off) => {
    const out = { $b: view, $o: off };
    if (p.$l !== undefined) out.$l = p.$l;
    if (p.$pr !== undefined) out.$pr = p.$pr;
    return out;
  };
  // Single-element field or boxed-local fast path: a plain accessor object avoids `new Proxy`,
  // `parseIdx`, `Reflect.*`, and `_field_view` WeakMap/Map churn on hot atomic/mutex casts.
  if (p.$s === undefined && p.$w === undefined && p.$b !== null && typeof p.$b === "object") {
    if (isFieldKey) {
      const obj = p.$b;
      const key = p.$o;
      const isStrKey = typeof key === "string";
      const view = _tag_view({
        length: 1,
        get 0() {
          const cur = isStrKey && !Object.prototype.hasOwnProperty.call(obj, key)
            ? undefined
            : obj[key];
          if (cur === undefined) return undefined;
          if (readFn.length >= 2 && typeof writeFn === "function") {
            return readFn(cur, (val) => {
              const converted = writeFn(val);
              if (direct) globalThis.__rt._set_prop(obj, key, converted);
              else globalThis.__rt._put(obj, key, converted);
            });
          }
          return readFn(cur);
        },
        set 0(value) {
          if (typeof writeFn !== "function") {
            throw __rt.abort_error(new Error(
              "mires: cannot write through a read-only POD pointer view",
            ));
          }
          const converted = writeFn(value);
          if (direct) {
            globalThis.__rt._set_prop(obj, key, converted);
          } else {
            globalThis.__rt._put(obj, key, converted);
          }
        },
      });
      _has_views = true;
      if (p.$pr !== undefined) {
        const meta = tag !== undefined ? { buf: obj, tag, orig: p } : { buf: obj };
        globalThis.__rt._pod_view_of.set(view, meta);
        return p.$l !== undefined ? { $b: view, $o: 0, $l: p.$l, $pr: p } : { $b: view, $o: 0, $pr: p };
      }
      if (p.$f === 1 || p.$bo !== undefined) {
        if (globalThis.__rt._field_view_of === null) globalThis.__rt._field_view_of = _make_field_view_of();
        const info = { obj, key, view };
        if (p.$bo !== undefined) info.bo = p.$bo;
        if (p.$f === 1) info.f = true;
        if (p.$ps !== undefined) info.ps = p.$ps;
        globalThis.__rt._field_view_of.set(view, info);
        const meta = tag !== undefined ? { buf: obj, tag, orig: p } : { buf: obj };
        globalThis.__rt._pod_view_of.set(view, meta);
        return wrapSlot(view, 0);
      }
      const fbuf = globalThis.__rt._field_view(obj, key, p.$bo, false, p.$ps);
      globalThis.__rt._pod_view_of.set(
        view,
        tag !== undefined ? { buf: fbuf, tag, orig: p } : { buf: fbuf },
      );
      return wrapSlot(view, 0);
    }
    if (
      p.$o === 0 &&
      p.$pr === undefined &&
      Array.isArray(p.$b) &&
      p.$b.length === 1 &&
      globalThis.__rt._boxed !== null &&
      globalThis.__rt._boxed.has(p.$b)
    ) {
      const boxBuf = p.$b;
      const view = _tag_view({
        length: 1,
        get 0() {
          const cur = boxBuf[0];
          if (cur === undefined) return undefined;
          if (readFn.length >= 2 && typeof writeFn === "function") {
            return readFn(cur, (val) => {
              const converted = writeFn(val);
              if (direct) boxBuf[0] = converted;
              else globalThis.__rt._put(boxBuf, 0, converted);
            });
          }
          return readFn(cur);
        },
        set 0(value) {
          if (typeof writeFn !== "function") {
            throw __rt.abort_error(new Error(
              "mires: cannot write through a read-only POD pointer view",
            ));
          }
          const converted = writeFn(value);
          if (direct) {
            boxBuf[0] = converted;
          } else {
            globalThis.__rt._put(boxBuf, 0, converted);
          }
        },
      });
      _has_views = true;
      globalThis.__rt._pod_view_of.set(
        view,
        tag !== undefined ? { buf: boxBuf, tag } : { buf: boxBuf },
      );
      return wrapSlot(view, 0);
    }
  }
  if (p.$s !== undefined) {
    const parseIdx = globalThis.__rt._parse_idx;
    const vs = globalThis.__rt._view_sym;
    _has_views = true;
    if (ArrayBuffer.isView(p.$b) && p.$b.BYTES_PER_ELEMENT === p.$s) {
      const rawBytes = new Uint8Array(p.$b.buffer, p.$b.byteOffset, p.$b.byteLength);
      const view = new Proxy([], {
        get(_t, prop, receiver) {
          if (prop === vs) return 1;
          if (prop === "length") return rawBytes.length;
          if (typeof prop === "string") {
            const idx = parseIdx(prop);
            if (idx >= 0) return readFn(rawBytes[idx]);
          }
          return Reflect.get(_t, prop, receiver);
        },
        set(_t, prop, value, receiver) {
          if (typeof prop === "string") {
            const idx = parseIdx(prop);
            if (idx >= 0) {
              if (typeof writeFn !== "function") {
                throw __rt.abort_error(new Error(
                  "mires: cannot write through a read-only POD pointer view",
                ));
              }
              rawBytes[idx] = writeFn(value);
              return true;
            }
          }
          return Reflect.set(_t, prop, value, receiver);
        },
        has(_t, prop) {
          if (typeof prop === "string") {
            const idx = parseIdx(prop);
            if (idx >= 0) return idx < rawBytes.length;
          }
          return Reflect.has(_t, prop);
        },
      });
      globalThis.__rt._pod_view_of.set(view, { buf: rawBytes });
      return wrapSlot(view, p.$o);
    }
    const sc = p.$s;
    const failScaled = () => {
      throw __rt.abort_error(new Error(
        "mires: cannot view " + sc + "-byte non-scalar elements as a byte slice",
      ));
    };
    const refuseView = new Proxy([], {
      get(_t, prop, receiver) {
        if (prop === vs) return 1;
        if (typeof prop === "string" && parseIdx(prop) >= 0) failScaled();
        return Reflect.get(_t, prop, receiver);
      },
      set(_t, prop, value, receiver) {
        if (typeof prop === "string" && parseIdx(prop) >= 0) failScaled();
        return Reflect.set(_t, prop, value, receiver);
      },
    });
    globalThis.__rt._pod_view_of.set(refuseView, { buf: p.$b, orig: p });
    return wrapSlot(refuseView, p.$o);
  }
  const srcBuf = isFieldKey
    ? globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps)
    : p.$b;
  const off = isFieldKey ? 0 : p.$o;
  const parseIdx = globalThis.__rt._parse_idx;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  const view = new Proxy([], {
    get(_t, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === "length") return srcBuf.length;
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const cur = srcBuf[idx];
          if (cur === undefined) return undefined;
          if (readFn.length >= 2 && typeof writeFn === "function") {
            return readFn(cur, (val) => {
              const converted = writeFn(val);
              if (direct) srcBuf[idx] = converted;
              else globalThis.__rt._put(srcBuf, idx, converted);
            });
          }
          return readFn(cur);
        }
      }
      return Reflect.get(_t, prop, receiver);
    },
    set(_t, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          if (typeof writeFn !== "function") {
            throw __rt.abort_error(new Error(
              "mires: cannot write through a read-only POD pointer view",
            ));
          }
          const converted = writeFn(value);
          if (direct) {
            srcBuf[idx] = converted;
          } else {
            globalThis.__rt._put(srcBuf, idx, converted);
          }
          return true;
        }
      }
      return Reflect.set(_t, prop, value, receiver);
    },
    has(_t, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return idx < srcBuf.length;
        }
      }
      return Reflect.has(_t, prop);
    },
  });
  globalThis.__rt._pod_view_of.set(
    view,
    tag !== undefined ? (isFieldKey ? { buf: srcBuf, tag, orig: p } : { buf: srcBuf, tag }) : { buf: srcBuf },
  );
  return wrapSlot(view, off);
};
// Lossless `u8`/`i8` <-> `bool` view conversions: valid booleans (`0`/`1`) observe strict JS
// `false`/`true`, while non-`0`/`1` bytes survive untyped copies, `ptr::swap`, and
// `MaybeUninit<bool>` round-trips without collapsing to `1`.
function _byte_to_bool(v) {
  if (v === undefined || typeof v === "boolean") return v;
  const b = v & 255;
  return b === 0 ? false : b === 1 ? true : b;
}
function _bool_to_u8(v) {
  return v === undefined ? undefined : typeof v === "number" ? v & 255 : v ? 1 : 0;
}
function _bool_to_i8(v) {
  return v === undefined ? undefined : typeof v === "number" ? (v << 24) >> 24 : v ? 1 : 0;
}

// Field-offset layout metadata for `(p as *const Agg).byte_add(offset_of!(...)).cast::<Field>()`
// (e.g. `Option::as_slice` / `Option::as_mut_slice`). Populated lazily by `scale(..., fm)`.
globalThis.__rt._fm_of = null;
globalThis.__rt._field_views = null;
globalThis.__rt._field_view_of = null;

globalThis.__rt._field_view = (obj, key, bo, f, ps) => {
  if (globalThis.__rt._field_view_of === null) {
    globalThis.__rt._field_view_of = _make_field_view_of();
  }
  let cached = _fvs_fb !== null ? _fvs_fb.get(obj) : undefined;
  if (cached === undefined) cached = obj[_fvs_sym];
  let multi = null;
  if (cached !== undefined) {
    const singleInfo = cached[_fv_sym];
    if (singleInfo !== undefined && singleInfo.view === cached) {
      if (singleInfo.obj === obj) {
        if (singleInfo.key === key) {
          _fv_update_info(singleInfo, bo, f, ps);
          return cached;
        }
        multi = new Map();
        multi.set(singleInfo.key, cached);
        _fvs_set(obj, { owner: obj, map: multi });
      }
    } else if (cached.owner === obj && cached.map !== undefined) {
      multi = cached.map;
      const existing = multi.get(key);
      if (existing !== undefined) {
        const info = existing[_fv_sym];
        if (info !== undefined && info.view === existing) {
          _fv_update_info(info, bo, f, ps);
        }
        return existing;
      }
    }
  }
  const view = _fv_make(obj, key, bo, f, ps);
  if (multi !== null) {
    multi.set(key, view);
  } else {
    _fvs_set(obj, view);
  }
  return view;
};
const _fv_sym = Symbol("mires.fv");
const _fvs_sym = Symbol("mires.fvs");
const _fv_slot_sym = Symbol("mires.fvs0");
const _fv_has = Object.prototype.hasOwnProperty;
const _fv_desc = { value: undefined, writable: true, configurable: true };
let _fv_fb = null;
let _fvs_fb = null;
let _fv_ctor = null;
function _fv_make(obj, key, bo, f, ps) {
  if (_fv_ctor === null) {
    const _FV = function(o, k, b, fl, p, isStr) {
      this.obj = o;
      this.key = k;
      this.view = this;
      this.bo = b;
      this.f = fl;
      this.ps = p;
      this._s = isStr;
      this[_fv_sym] = this;
    };
    const proto = Object.create(null);
    Object.defineProperty(proto, "length", { value: 1, configurable: true });
    Object.defineProperty(proto, globalThis.__rt._view_sym, { value: 1 });
    Object.defineProperty(proto, "0", {
      get() {
        return this._s && !_fv_has.call(this.obj, this.key) ? undefined : this.obj[this.key];
      },
      set(v) {
        globalThis.__rt._set_prop(this.obj, this.key, v);
      },
      configurable: true,
    });
    _FV.prototype = proto;
    _fv_ctor = _FV;
  }
  _has_views = true;
  return new _fv_ctor(obj, key, bo, f ? true : undefined, ps, typeof key === "string");
}
function _thin_field1(slot) {
  if (slot.$f !== 1 && typeof slot.$o !== "string") return slot;
  const b = slot.$b;
  if (b === null || typeof b !== "object") return slot;
  const bo = slot.$bo;
  const f = slot.$f === 1;
  const ps = slot.$ps;
  let fv = slot[_fv_slot_sym];
  if (
    fv === undefined ||
    fv.obj !== b ||
    fv.key !== slot.$o ||
    (bo !== undefined && fv.bo === undefined) ||
    (f && !fv.f) ||
    (ps !== undefined && (fv.ps === undefined || ps > fv.ps))
  ) {
    fv = globalThis.__rt._field_view(b, slot.$o, bo, f, ps);
    if (globalThis.__rt._fast_sym) {
      try {
        slot[_fv_slot_sym] = fv;
      } catch (_) {}
    } else {
      try {
        _fv_desc.value = fv;
        Object.defineProperty(slot, _fv_slot_sym, _fv_desc);
        _fv_desc.value = undefined;
      } catch (_) {
        _fv_desc.value = undefined;
      }
    }
  }
  return { $b: fv, $o: 0 };
}
function _make_field_view_of() {
  return {
    get: (k) => {
      if (k === null || (typeof k !== "object" && typeof k !== "function")) return undefined;
      if (_fv_fb !== null) {
        const fv = _fv_fb.get(k);
        if (fv !== undefined) return fv;
      }
      const v = k[_fv_sym];
      return v !== undefined && v.view === k ? v : undefined;
    },
    set(k, v) {
      if (k !== null && (typeof k === "object" || typeof k === "function")) {
        let tagged = v !== null && typeof v === "object";
        if (tagged && v.view !== k) {
          try {
            v.view = k;
          } catch (_) {
            tagged = false;
          }
        }
        if (tagged) {
          try {
            if (k[_fv_sym] !== undefined && _fv_has.call(k, _fv_sym)) {
              k[_fv_sym] = v;
            } else {
              _fv_desc.value = v;
              Object.defineProperty(k, _fv_sym, _fv_desc);
              _fv_desc.value = undefined;
            }
            if (_fv_fb !== null) _fv_fb.delete(k);
            return this;
          } catch (_) {
            _fv_desc.value = undefined;
          }
        }
        if (_fv_fb === null) _fv_fb = new WeakMap();
        _fv_fb.set(k, v);
      }
      return this;
    },
    has: (k) => {
      if (k === null || (typeof k !== "object" && typeof k !== "function")) return false;
      if (_fv_fb !== null && _fv_fb.has(k)) return true;
      const v = k[_fv_sym];
      return v !== undefined && v.view === k;
    },
  };
}
function _fvs_set(obj, val) {
  "use strict";
  if (globalThis.__rt._fast_sym) {
    try {
      obj[_fvs_sym] = val;
      if (_fvs_fb !== null) _fvs_fb.delete(obj);
      return;
    } catch (_) {}
  } else {
    if (obj[_fvs_sym] !== undefined && _fv_has.call(obj, _fvs_sym)) {
      try {
        obj[_fvs_sym] = val;
        if (_fvs_fb !== null) _fvs_fb.delete(obj);
        return;
      } catch (_) {}
    } else {
      try {
        _fv_desc.value = val;
        Object.defineProperty(obj, _fvs_sym, _fv_desc);
        _fv_desc.value = undefined;
        return;
      } catch (_) {
        _fv_desc.value = undefined;
      }
    }
  }
  if (_fvs_fb === null) _fvs_fb = new WeakMap();
  _fvs_fb.set(obj, val);
}
function _fv_update_info(info, bo, f, ps) {
  if (bo !== undefined && info.bo === undefined) info.bo = bo;
  if (f && !info.f) info.f = true;
  if (ps !== undefined && (info.ps === undefined || ps > info.ps)) info.ps = ps;
}

// Raw pointer to a non-zero-offset field inside a slot-pointed container
// (`&raw const (*ptr).data` in `Arc::as_ptr` / `Rc::as_ptr` / `container_of`).
// Records `parent_obj -> parent_slot` (and `field_val -> field_slot` for indirect fields)
// in `_boxes` so erasing through `*const ()` and backing up via `byte_sub(offset)` recover
// the original enclosing allocation slot even under `typed_heap_enabled`.
globalThis.__rt.field_ptr = (parent, key, mode, offset) => {
  if (typeof parent === "number") return (parent + offset) >>> 0;
  if (parent === null || parent === undefined) return offset >>> 0;
  if (typeof parent.$b === "number") {
    return (parent.$b + (typeof parent.$o === "number" ? parent.$o : 0) + offset) >>> 0;
  }
  const obj = parent.$b[parent.$o];
  const boxes = globalThis.__rt._boxes;
  if (obj !== null && typeof obj === "object" && boxes !== null) {
    boxes.set(obj, parent);
  }
  if (mode === 1) {
    if (obj !== null && typeof obj === "object" && boxes !== null) {
      const val = typeof key === "string" && !Object.prototype.hasOwnProperty.call(obj, key) ? undefined : obj[key];
      if (val !== null && typeof val === "object") {
        const cur = boxes.get(val);
        if (
          cur !== undefined &&
          cur.$b === obj &&
          cur.$o === key &&
          cur.$f === 1 &&
          cur.$bo === offset &&
          cur.$ps === undefined &&
          cur.$s === undefined &&
          cur.$w === undefined &&
          cur.$l === undefined
        ) {
          return cur;
        }
        const out = { $b: obj, $o: key, $f: 1, $bo: offset };
        boxes.set(val, out);
        return out;
      }
    }
    return { $b: obj, $o: key, $f: 1, $bo: offset };
  }
  if (mode === 2 && obj !== null && typeof obj === "object") {
    return { $b: globalThis.__rt._field_view(obj, key, offset, false), $o: 0 };
  }
  return { $b: obj, $o: key, $bo: offset };
};

globalThis.__rt._extract_field_back = (p) => {
  if (p === null || typeof p !== "object") return undefined;
  if (p.$fp !== undefined) return p;
  if (typeof p.$o === "number" && p.$o < 0 && p.$b !== null && typeof p.$b === "object") {
    const s = p.$s;
    if (globalThis.__rt._field_view_of !== null) {
      const pb = p.$b;
      let fv = _fv_fb !== null ? _fv_fb.get(pb) : undefined;
      if (fv === undefined) {
        const raw = pb[_fv_sym];
        if (raw !== undefined && raw.view === pb) fv = raw;
      }
      if (fv !== undefined) {
        return _mk_fp(fv.obj, fv.key, p.$o, s, fv.bo, fv.ps, fv.f);
      }
    }
    if (globalThis.__rt._bv !== null && globalThis.__rt._bv.field_back !== undefined) {
      const hit = globalThis.__rt._bv.field_back(p);
      if (hit !== undefined) {
        if (s !== undefined && hit.$s === undefined) {
          const hm = _fp_meta !== null ? _fp_meta.get(hit) : undefined;
          return _mk_fp(
            hit.$fp,
            hit.$fk,
            hit.$bo,
            s,
            hm !== undefined ? hm.bo : undefined,
            hm !== undefined ? hm.ps : undefined,
            hm !== undefined ? hm.f : false,
          );
        }
        return hit;
      }
    }
    const slot = globalThis.__rt._boxes.get(p.$b);
    if (slot !== undefined && slot.$f === 1) {
      return _mk_fp(slot.$b, slot.$o, p.$o, s, slot.$bo, slot.$ps, true);
    }
    if (globalThis.__rt._boxed.has(p.$b)) {
      const held = p.$b[0];
      if (held !== null && typeof held === "object") {
        const hslot = globalThis.__rt._boxes.get(held);
        if (hslot !== undefined && hslot.$f === 1) {
          return _mk_fp(hslot.$b, hslot.$o, p.$o, s, hslot.$bo, hslot.$ps, true);
        }
      }
    }
  }
  return undefined;
};

function _unproject_resolve(p, pairs) {
  if (p === null || typeof p !== "object") return undefined;
  let fp;
  let fk;
  let bo;
  let s;
  if (p.$fp !== undefined) {
    fp = p.$fp;
    fk = p.$fk;
    bo = p.$bo;
    s = p.$s;
  } else if (typeof p.$o === "number" && p.$o < 0 && p.$b !== null && typeof p.$b === "object") {
    s = p.$s;
    bo = p.$o;
    const pb = p.$b;
    let fv;
    if (globalThis.__rt._field_view_of !== null) {
      fv = _fv_fb !== null ? _fv_fb.get(pb) : undefined;
      if (fv === undefined) {
        const raw = pb[_fv_sym];
        if (raw !== undefined && raw.view === pb) fv = raw;
      }
    }
    if (fv !== undefined) {
      fp = fv.obj;
      fk = fv.key;
    } else {
      const bv = globalThis.__rt._bv;
      const hit = bv !== null && bv.field_back !== undefined ? bv.field_back(p) : undefined;
      if (hit !== undefined) {
        fp = hit.$fp;
        fk = hit.$fk;
        bo = hit.$bo;
        if (hit.$s !== undefined) s = hit.$s;
      } else {
        const slot = globalThis.__rt._boxes.get(p.$b);
        if (slot !== undefined && slot.$f === 1) {
          fp = slot.$b;
          fk = slot.$o;
        } else if (globalThis.__rt._boxed.has(p.$b)) {
          const held = p.$b[0];
          if (held === null || typeof held !== "object") return undefined;
          const hslot = globalThis.__rt._boxes.get(held);
          if (hslot === undefined || hslot.$f !== 1) return undefined;
          fp = hslot.$b;
          fk = hslot.$o;
        } else {
          return undefined;
        }
      }
    }
  } else {
    return undefined;
  }
  for (let i = 0; i < pairs.length; i += 3) {
    if (
      fk === pairs[i] &&
      bo === -pairs[i + 1] &&
      (s === undefined || pairs[i + 2] === 0 || s <= pairs[i + 2])
    ) {
      const slot = globalThis.__rt._boxes.get(fp);
      if (slot !== undefined && slot.$b[slot.$o] === fp) return slot;
      return globalThis.__rt.box(fp);
    }
  }
  return undefined;
}

globalThis.__rt.unproject_field = (p, pairs) => {
  if (typeof p === "number") {
    return p > 0 && p < 4096 ? globalThis.__rt._dangling(p) : p;
  }
  if (p !== null && typeof p === "object" && typeof p.$b === "number" && p.$pr === undefined && p.$fp === undefined) {
    const addr = (p.$b + (typeof p.$o === "number" ? p.$o : 0)) >>> 0;
    return addr > 0 && addr < 4096 ? globalThis.__rt._dangling(addr) : addr;
  }
  const hit = _unproject_resolve(p, pairs);
  if (hit !== undefined) return hit;
  throw __rt.abort_error(new Error(
    "mires: this pointer does not name a valid offset field of the target aggregate",
  ));
};

globalThis.__rt.unproject_field_or = (p, pairs, fallback) => {
  const hit = _unproject_resolve(p, pairs);
  if (hit !== undefined) return hit;
  return fallback(p);
};

// Distinct-size multi-byte POD re-striding view (e.g. `slice::align_to` casting
// `*const U64 -> *const U64U64U32`).
globalThis.__rt.pod_stride_view = (p, fromSize, toSize, packFrom, unpackTo, packTo, unpackFrom) => {
  if (p === null || typeof p !== "object" || p.$b === undefined) return p;
  if (typeof p.$b === "number") return (p.$b + (typeof p.$o === "number" ? p.$o * fromSize : 0)) >>> 0;
  if (globalThis.__rt._pod_view_of === null) globalThis.__rt._pod_view_of = new WeakMap();
  const isFieldKey = typeof p.$o === "string" || p.$f === 1;
  const srcBuf = isFieldKey
    ? globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps)
    : p.$b;
  const baseByte = (isFieldKey ? 0 : p.$o) * fromSize;
  const writeBack = (idx, val) => {
    const inBytes = packTo(val);
    const start = baseByte + idx * toSize;
    let pos = 0;
    while (pos < toSize) {
      const abs = start + pos;
      const el = Math.floor(abs / fromSize);
      const off = abs - el * fromSize;
      const chunk = Math.min(toSize - pos, fromSize - off);
      const bytes = packFrom(srcBuf[el]);
      for (let k = 0; k < chunk; k++) bytes[off + k] = inBytes[pos + k];
      globalThis.__rt._put(srcBuf, el, unpackFrom(bytes));
      pos += chunk;
    }
  };
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  const view = new Proxy([], {
    get(_t, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === "length") {
        return Math.max(0, Math.floor((srcBuf.length * fromSize - baseByte) / toSize));
      }
      if (typeof prop === "string") {
        const idx = Number(prop);
        if (Number.isInteger(idx) && idx >= 0 && String(idx) === prop) {
          const out = new Uint8Array(toSize);
          const start = baseByte + idx * toSize;
          let pos = 0;
          while (pos < toSize) {
            const abs = start + pos;
            const el = Math.floor(abs / fromSize);
            const off = abs - el * fromSize;
            const chunk = Math.min(toSize - pos, fromSize - off);
            const bytes = packFrom(srcBuf[el]);
            for (let k = 0; k < chunk; k++) out[pos + k] = bytes[off + k];
            pos += chunk;
          }
          const decoded = unpackTo(out);
          if (decoded !== null && typeof decoded === "object") {
            return new Proxy(decoded, {
              set(obj, k, v, r) {
                const ok = Reflect.set(obj, k, v, r);
                writeBack(idx, obj);
                return ok;
              },
            });
          }
          return decoded;
        }
      }
      return Reflect.get(_t, prop, receiver);
    },
    set(_t, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = Number(prop);
        if (Number.isInteger(idx) && idx >= 0 && String(idx) === prop) {
          writeBack(idx, value);
          return true;
        }
      }
      return Reflect.set(_t, prop, value, receiver);
    },
    has(_t, prop) {
      if (typeof prop === "string") {
        const idx = Number(prop);
        if (Number.isInteger(idx) && idx >= 0 && String(idx) === prop) {
          return idx < Math.max(0, Math.floor((srcBuf.length * fromSize - baseByte) / toSize));
        }
      }
      return Reflect.has(_t, prop);
    },
  });
  globalThis.__rt._pod_view_of.set(view, { buf: srcBuf });
  return { $b: view, $o: 0 };
};

globalThis.__rt._resolve_fm = (p, size, tfp) => {
  if (
    globalThis.__rt._fm_of === null ||
    p.$s === undefined ||
    (p.$s === size && tfp === undefined) ||
    typeof p.$o !== "number" ||
    p.$o < 0
  ) {
    return undefined;
  }
  const buf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(p.$b) : p.$b;
  const fm = globalThis.__rt._fm_of.get(buf);
  if (fm === undefined) return undefined;
  const elemIdx = Math.floor(p.$o / p.$s);
  const rem = p.$o - elemIdx * p.$s;
  const elem = buf[elemIdx];
  const isObj = elem !== null && elem !== undefined && typeof elem === "object";
  const sameSize = p.$s === size;
  let fallback;
  for (let i = 0; i < fm.length; i++) {
    const e = fm[i];
    if (e[0] === rem && e[2] === size) {
      if (sameSize && (e.length < 5 || e[4] !== tfp)) continue;
      if (e[1] === null) {
        return { $b: buf, $o: elemIdx };
      }
      if (!isObj) continue;
      if (e.length < 4 || elem.TAG === e[3]) {
        return { $b: globalThis.__rt._field_view(elem, e[1]), $o: 0 };
      }
      if (fallback === undefined) fallback = e;
    }
  }
  if (fallback !== undefined && isObj) {
    return { $b: globalThis.__rt._field_view(elem, fallback[1]), $o: 0 };
  }
  return undefined;
};

globalThis.__rt.pod_window_slot = (p, w) => {
  if (p === null || typeof p !== "object") return p;
  const width = w === undefined ? 1 : w;
  if (p.$fp !== undefined) return p;
  if (typeof p.$o === "string" || p.$f === 1) {
    return { $b: globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps), $o: 0, $w: width };
  }
  if (
    w === undefined &&
    Object.prototype.hasOwnProperty.call(p, "$w") &&
    p.$w !== undefined &&
    p.$b !== null &&
    typeof p.$b === "object"
  ) {
    return { $b: [globalThis.__rt.array_ref(p, p.$w)], $o: 0, $w: 1 };
  }
  return { $b: p.$b, $o: p.$o, $w: width };
};

globalThis.__rt.pod_unproject_or = (p, key, fallback) => {
  const hit = _unproject_step_chain(p, key);
  if (hit !== undefined) return hit;
  return fallback(p);
};

globalThis.__rt.pod_enum_payload = (p, key) => {
  if (p !== null && typeof p === "object" && p.$b !== undefined) {
    const elem = p.$b[p.$o];
    if (elem !== null && elem !== undefined && typeof elem === "object") {
      return { $b: globalThis.__rt._field_view(elem, key), $o: 0 };
    }
  }
  return p;
};

globalThis.__rt.pod_field_unwrap = (p, size, tfp) => {
  if (
    p !== null &&
    typeof p === "object" &&
    p.$s === size &&
    globalThis.__rt._fm_of !== null
  ) {
    const hit = globalThis.__rt._resolve_fm(p, size, tfp);
    if (hit !== undefined) return hit;
  }
  return p;
};

globalThis.__rt.pod_field_byte = (p, len) => {
  if (
    p !== null &&
    typeof p === "object" &&
    p.$s !== undefined &&
    len === 1 &&
    globalThis.__rt._fm_of !== null
  ) {
    const hit = globalThis.__rt._resolve_fm(p, 1);
    if (hit !== undefined) return hit;
  }
  return p;
};

// Memoized structural integer IDs for POD DAG descriptors, keyed by DAG array identity.
globalThis.__rt._dag_sigs = null;
globalThis.__rt._dag_sig = (dag) => {
  if (globalThis.__rt._dag_sigs === null) globalThis.__rt._dag_sigs = new WeakMap();
  let id = globalThis.__rt._dag_sigs.get(dag);
  if (id === undefined) {
    if (_dag_sig_ids === null) _dag_sig_ids = new Map();
    const json = JSON.stringify(dag);
    id = _dag_sig_ids.get(json);
    if (id === undefined) {
      id = ++_dag_sig_seq;
      _dag_sig_ids.set(json, id);
    }
    globalThis.__rt._dag_sigs.set(dag, id);
  }
  return id;
};
let _dag_sig_ids = null;
let _dag_sig_seq = 0;

// DAG-driven aliasing byte views for zero-padding byte-oriented POD aggregates
// (e.g. `generic_array::GenericArray<u8, N>` and `semver::Identifier`).
globalThis.__rt._pod_byte_views = null;
globalThis.__rt._pod_unbyte_of = null;
globalThis.__rt._pod_unbytes = null;
globalThis.__rt._unbyte_elem_of = null;
globalThis.__rt._pod_arr_views = null;

globalThis.__rt._dag_init = (dag, nid) => {
  const n = dag[nid];
  if (typeof n === "number") {
    return n === 3 ? BigInt("0") : n === 4 ? false : n === 5 ? undefined : 0;
  }
  if (typeof n === "string") {
    const parts = globalThis.__rt._scalar_parts(n);
    if (parts !== null && parts.kind === "b") return false;
    return parts !== null && parts.bits > 32 && parts.kind !== "f" ? BigInt("0") : 0;
  }
  const tag = n[0];
  if (tag === "b") {
    return n[1] ? new Int8Array(n[2]) : new Uint8Array(n[2]);
  }
  if (tag === "a") {
    const out = new Array(n[3]);
    for (let i = 0; i < n[3]; i++) out[i] = globalThis.__rt._dag_init(dag, n[1]);
    return out;
  }
  if (tag === "t") {
    const out = new Array(n[1]);
    for (let i = 2; i < n.length; i++) out[n[i][1]] = globalThis.__rt._dag_init(dag, n[i][2]);
    return out;
  }
  const out = {};
  const zsts = n[1];
  for (let i = 0; i < zsts.length; i++) globalThis.__rt._set_prop(out, zsts[i], undefined);
  for (let i = 2; i < n.length; i++) globalThis.__rt._set_prop(out, n[i][1], globalThis.__rt._dag_init(dag, n[i][2]));
  return out;
};

globalThis.__rt._dag_clone = (dag, nid, val) => {
  if (val === undefined || val === null) return val;
  const n = dag[nid];
  if (typeof n === "number" || typeof n === "string") return val;
  const tag = n[0];
  if (tag === "b") {
    return n[1] ? new Int8Array(val) : new Uint8Array(val);
  }
  if (tag === "a") {
    const out = new Array(n[3]);
    for (let i = 0; i < n[3]; i++) out[i] = globalThis.__rt._dag_clone(dag, n[1], val[i]);
    return out;
  }
  if (tag === "t") {
    const out = new Array(n[1]);
    for (let i = 2; i < n.length; i++) out[n[i][1]] = globalThis.__rt._dag_clone(dag, n[i][2], val[n[i][1]]);
    return out;
  }
  const out = {};
  const zsts = n[1];
  for (let i = 0; i < zsts.length; i++) globalThis.__rt._set_prop(out, zsts[i], undefined);
  for (let i = 2; i < n.length; i++) {
    const k = n[i][1];
    const fv = typeof k === "string" && !Object.prototype.hasOwnProperty.call(val, k) ? undefined : val[k];
    globalThis.__rt._set_prop(out, k, globalThis.__rt._dag_clone(dag, n[i][2], fv));
  }
  return out;
};

globalThis.__rt._dag_read_byte = (dag, nid, val, off, signed) => {
  while (true) {
    if (val === undefined) return undefined;
    const n = dag[nid];
    if (typeof n === "number") {
      let b;
      if (n === 2) {
        const a = typeof val === "number" ? (val >>> 0) : (globalThis.__rt.addr(val, 1) >>> 0);
        b = (a >>> (off * 8)) & 255;
      } else {
        b = val & 255;
      }
      return signed && b > 127 ? b - 256 : b;
    }
    if (typeof n === "string") {
      const parts = globalThis.__rt._scalar_parts(n);
      let b;
      if (parts.kind === "b") {
        b = val ? 1 : 0;
      } else if (parts.kind === "f") {
        const dv = _dag_fbuf || (_dag_fbuf = new DataView(new ArrayBuffer(8)));
        if (parts.bits === 32) dv.setFloat32(0, val, true);
        else dv.setFloat64(0, val, true);
        b = dv.getUint8(off);
      } else if (parts.bits <= 32) {
        b = (val >>> (off * 8)) & 255;
      } else {
        b = Number((BigInt.asUintN(parts.bits, val) >> BigInt(off * 8)) & BigInt("255"));
      }
      return signed && b > 127 ? b - 256 : b;
    }
    if (n[0] === "b") {
      const b = val[off] & 255;
      return signed && b > 127 ? b - 256 : b;
    }
    if (n[0] === "a") {
      const idx = Math.floor(off / n[2]);
      off -= idx * n[2];
      val = val[idx];
      nid = n[1];
      continue;
    }
    let found = false;
    for (let i = 2; i < n.length; i++) {
      const f = n[i];
      if (off >= f[0] && off < f[0] + f[3]) {
        off -= f[0];
        val = val[f[1]];
        nid = f[2];
        found = true;
        break;
      }
    }
    if (!found) return undefined;
  }
};
let _dag_fbuf = null;
let _dag_bpaths = null;
function _dag_byte_paths(dag, size) {
  if (size <= 0 || size > 256) return null;
  if (_dag_bpaths === null) _dag_bpaths = new WeakMap();
  let cached = _dag_bpaths.get(dag);
  if (cached !== undefined) return cached;
  const root = dag.length - 1;
  const rootNode = dag[root];
  if (typeof rootNode === "number" || typeof rootNode === "string") {
    _dag_bpaths.set(dag, null);
    return null;
  }
  const paths = new Array(size);
  const stack = [];
  let filled = 0;
  const walk = (nid, baseOff) => {
    const n = dag[nid];
    if (typeof n === "number") {
      if (n !== 0 && n !== 1) return false;
      if (baseOff >= size) return false;
      const entry = stack.slice();
      entry.push(n === 1);
      paths[baseOff] = entry;
      filled++;
      return true;
    }
    if (typeof n === "string") return false;
    if (n[0] === "b") return false;
    if (n[0] === "a") {
      const elemId = n[1], esz = n[2], len = n[3];
      for (let i = 0; i < len; i++) {
        stack.push(i);
        if (!walk(elemId, baseOff + i * esz)) return false;
        stack.pop();
      }
      return true;
    }
    for (let i = 2; i < n.length; i++) {
      const f = n[i];
      if (f[1] === "__proto__") return false;
      stack.push(f[1]);
      if (!walk(f[2], baseOff + f[0])) return false;
      stack.pop();
    }
    return true;
  };
  cached = walk(root, 0) && filled === size ? paths : null;
  _dag_bpaths.set(dag, cached);
  return cached;
}

globalThis.__rt._dag_write_byte = (dag, nid, container, prop, off, byte) => {
  while (true) {
    const n = dag[nid];
    if (typeof n === "number") {
      const b = byte & 255;
      if (n === 2) {
        const curVal = typeof prop === "string" && !Object.prototype.hasOwnProperty.call(container, prop) ? undefined : container[prop];
        const cur = typeof curVal === "number"
          ? (curVal >>> 0)
          : (curVal === undefined ? 0 : globalThis.__rt.addr(curVal, 1) >>> 0);
        const shift = off * 8;
        globalThis.__rt._set_prop(container, prop, ((cur & ~(255 << shift)) | (b << shift)) >>> 0);
      } else {
        globalThis.__rt._set_prop(container, prop, n === 1 && b > 127 ? b - 256 : b);
      }
      return;
    }
    if (typeof n === "string") {
      globalThis.__rt._byte_store(container, prop, off, globalThis.__rt._scalar_parts(n), byte);
      return;
    }
    let cur = typeof prop === "string" && !Object.prototype.hasOwnProperty.call(container, prop) ? undefined : container[prop];
    if (cur === undefined) {
      cur = globalThis.__rt._dag_init(dag, nid);
      globalThis.__rt._set_prop(container, prop, cur);
    }
    if (n[0] === "b") {
      const b = byte & 255;
      cur[off] = n[1] && b > 127 ? b - 256 : b;
      return;
    }
    if (n[0] === "a") {
      const idx = Math.floor(off / n[2]);
      off -= idx * n[2];
      container = cur;
      prop = idx;
      nid = n[1];
      continue;
    }
    let found = false;
    for (let i = 2; i < n.length; i++) {
      const f = n[i];
      if (off >= f[0] && off < f[0] + f[3]) {
        off -= f[0];
        container = cur;
        prop = f[1];
        nid = f[2];
        found = true;
        break;
      }
    }
    if (!found) return;
  }
};

globalThis.__rt._dag_write_sub = (dag, nid, buf, baseOff, val) => {
  const n = dag[nid];
  if (typeof n === "number") {
    if (n === 2) {
      const a = typeof val === "number" ? (val >>> 0) : (val === undefined ? 0 : globalThis.__rt.addr(val, 1) >>> 0);
      buf[baseOff] = a & 255;
      buf[baseOff + 1] = (a >>> 8) & 255;
      buf[baseOff + 2] = (a >>> 16) & 255;
      buf[baseOff + 3] = (a >>> 24) & 255;
    } else {
      buf[baseOff] = val === undefined ? undefined : val & 255;
    }
    return;
  }
  if (typeof n === "string") {
    globalThis.__rt._scalar_store(buf, baseOff, globalThis.__rt._scalar_parts(n), val);
    return;
  }
  if (val === undefined || val === null) return;
  const tag = n[0];
  if (tag === "b") {
    const len = n[2];
    for (let i = 0; i < len; i++) buf[baseOff + i] = val[i] & 255;
    return;
  }
  if (tag === "a") {
    const elemId = n[1], esz = n[2], len = n[3];
    for (let i = 0; i < len; i++) {
      globalThis.__rt._dag_write_sub(dag, elemId, buf, baseOff + i * esz, val[i]);
    }
    return;
  }
  for (let i = 2; i < n.length; i++) {
    const f = n[i];
    globalThis.__rt._dag_write_sub(dag, f[2], buf, baseOff + f[0], val[f[1]]);
  }
};

globalThis.__rt._dag_alias = (dag, nid, buf, baseOff) => {
  const n = dag[nid];
  if (typeof n === "number") {
    if (n === 2) {
      const a = globalThis.__rt._scalar_load(buf, baseOff, globalThis.__rt._scalar_parts("u32"));
      return globalThis.__rt._live_addrs !== null && a >= 4096 ? globalThis.__rt.resolve_addr(a, 1) : a;
    }
    const b = buf[baseOff] & 255;
    return n === 1 && b > 127 ? b - 256 : b;
  }
  if (typeof n === "string") {
    return globalThis.__rt._scalar_load(buf, baseOff, globalThis.__rt._scalar_parts(n));
  }
  if (n[0] === "b") {
    const len = n[2];
    if (ArrayBuffer.isView(buf) && !(buf instanceof DataView)) {
      const Ctor = n[1] ? Int8Array : Uint8Array;
      return new Ctor(buf.buffer, buf.byteOffset + baseOff, len);
    }
    const bbuf = n[1] ? globalThis.__rt.byte_sign({ $b: buf, $o: 0 }, true).$b : buf;
    return globalThis.__rt._element_view(bbuf, baseOff, len, 1, true);
  }
  const spec = _dag_alias_spec(dag, nid);
  const t = spec.a >= 0 ? new Array(spec.a) : {};
  t[_dag_sb] = buf;
  t[_dag_so] = baseOff;
  return new Proxy(t, spec.h);
};
const _dag_sb = Symbol();
const _dag_so = Symbol();
const _dag_sc = Symbol();
let _dag_specs = null;
function _dag_alias_spec(dag, nid) {
  if (_dag_specs === null) _dag_specs = new WeakMap();
  let byNid = _dag_specs.get(dag);
  if (byNid === undefined) {
    byNid = new Array(dag.length);
    _dag_specs.set(dag, byNid);
  }
  let spec = byNid[nid];
  if (spec !== undefined) return spec;
  const n = dag[nid];
  const tag = n[0];
  if (tag === "a") {
    const elemId = n[1], esz = n[2], len = n[3];
    const elemNode = dag[elemId];
    const etype = typeof elemNode === "number" ? (elemNode === 2 ? 3 : 0) : typeof elemNode === "string" ? 1 : 2;
    const isSigned = etype === 0 && elemNode === 1;
    const parts = etype === 1
      ? globalThis.__rt._scalar_parts(elemNode)
      : etype === 3
      ? globalThis.__rt._scalar_parts("u32")
      : null;
    const parseIdx = globalThis.__rt._parse_idx;
    const allKeys = new Array(len + 1);
    for (let i = 0; i < len; i++) allKeys[i] = String(i);
    allKeys[len] = "length";
    const readElem = (t, i) => {
      const off = t[_dag_so] + i * esz;
      if (etype === 0) {
        const b = t[_dag_sb][off] & 255;
        return isSigned && b > 127 ? b - 256 : b;
      }
      if (etype === 1) return globalThis.__rt._scalar_load(t[_dag_sb], off, parts);
      if (etype === 3) {
        const a = globalThis.__rt._scalar_load(t[_dag_sb], off, parts);
        return globalThis.__rt._live_addrs !== null && a >= 4096 ? globalThis.__rt.resolve_addr(a, 1) : a;
      }
      let ch = t[_dag_sc];
      if (ch === undefined) {
        ch = new Array(len);
        t[_dag_sc] = ch;
      }
      let v = ch[i];
      if (v === undefined) {
        v = globalThis.__rt._dag_alias(dag, elemId, t[_dag_sb], off);
        ch[i] = v;
      }
      return v;
    };
    const writeElem = (t, i, v) => {
      const off = t[_dag_so] + i * esz;
      if (etype === 0) t[_dag_sb][off] = v & 255;
      else if (etype === 1) globalThis.__rt._scalar_store(t[_dag_sb], off, parts, v);
      else if (etype === 3) {
        const a = typeof v === "number" ? (v >>> 0) : (v === undefined ? 0 : globalThis.__rt.addr(v, 1) >>> 0);
        globalThis.__rt._scalar_store(t[_dag_sb], off, parts, a);
      }
      else globalThis.__rt._dag_write_sub(dag, elemId, t[_dag_sb], off, v);
    };
    spec = {
      a: len,
      h: {
        get(t, prop, r) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) return readElem(t, i);
          }
          return Reflect.get(t, prop, r);
        },
        set(t, prop, v) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) {
              writeElem(t, i, v);
              return true;
            }
          }
          t[prop] = v;
          return true;
        },
        has(t, prop) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) return true;
          }
          if (prop === _dag_sb || prop === _dag_so || prop === _dag_sc) return false;
          return prop in t;
        },
        ownKeys() {
          return allKeys;
        },
        getOwnPropertyDescriptor(t, prop) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) {
              return { value: readElem(t, i), writable: true, enumerable: true, configurable: true };
            }
          }
          if (prop === _dag_sb || prop === _dag_so || prop === _dag_sc) return undefined;
          return Object.getOwnPropertyDescriptor(t, prop);
        },
        defineProperty(t, prop, desc) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) {
              if ("value" in desc) writeElem(t, i, desc.value);
              return true;
            }
          }
          return Reflect.defineProperty(t, prop, desc);
        },
      },
    };
    byNid[nid] = spec;
    return spec;
  }
  const isTuple = tag === "t";
  const fields = Object.create(null);
  let zstSet = null;
  const allKeys = [];
  if (!isTuple) {
    const zsts = n[1];
    if (zsts.length > 0) {
      zstSet = Object.create(null);
      for (let i = 0; i < zsts.length; i++) {
        zstSet[zsts[i]] = 1;
        allKeys.push(zsts[i]);
      }
    }
  }
  for (let i = 2; i < n.length; i++) {
    const f = n[i];
    const key = isTuple ? String(f[1]) : f[1];
    const childId = f[2];
    const childNode = dag[childId];
    if (typeof childNode === "number") {
      fields[key] = childNode === 2
        ? { t: 3, o: f[0], p: globalThis.__rt._scalar_parts("u32") }
        : { t: 0, o: f[0], s: childNode === 1 };
    } else if (typeof childNode === "string") {
      fields[key] = { t: 1, o: f[0], p: globalThis.__rt._scalar_parts(childNode) };
    } else {
      fields[key] = { t: 2, o: f[0], c: childId };
    }
    allKeys.push(key);
  }
  if (isTuple) allKeys.push("length");
  const readField = (t, f, prop) => {
    const off = t[_dag_so] + f.o;
    if (f.t === 0) {
      const b = t[_dag_sb][off] & 255;
      return f.s && b > 127 ? b - 256 : b;
    }
    if (f.t === 1) return globalThis.__rt._scalar_load(t[_dag_sb], off, f.p);
    if (f.t === 3) {
      const a = globalThis.__rt._scalar_load(t[_dag_sb], off, f.p);
      return globalThis.__rt._live_addrs !== null && a >= 4096 ? globalThis.__rt.resolve_addr(a, 1) : a;
    }
    let ch = t[_dag_sc];
    if (ch === undefined) {
      ch = Object.create(null);
      t[_dag_sc] = ch;
    }
    let v = ch[prop];
    if (v === undefined) {
      v = globalThis.__rt._dag_alias(dag, f.c, t[_dag_sb], off);
      ch[prop] = v;
    }
    return v;
  };
  const writeField = (t, f, v) => {
    const off = t[_dag_so] + f.o;
    if (f.t === 0) t[_dag_sb][off] = v & 255;
    else if (f.t === 1) globalThis.__rt._scalar_store(t[_dag_sb], off, f.p, v);
    else if (f.t === 3) {
      const a = typeof v === "number" ? (v >>> 0) : (v === undefined ? 0 : globalThis.__rt.addr(v, 1) >>> 0);
      globalThis.__rt._scalar_store(t[_dag_sb], off, f.p, a);
    }
    else globalThis.__rt._dag_write_sub(dag, f.c, t[_dag_sb], off, v);
  };
  spec = {
    a: isTuple ? n[1] : -1,
    h: {
      get(t, prop, r) {
        if (typeof prop === "string") {
          const f = fields[prop];
          if (f !== undefined) return readField(t, f, prop);
          if (zstSet !== null && zstSet[prop] === 1) return undefined;
        }
        return isTuple ? Reflect.get(t, prop, r) : t[prop];
      },
      set(t, prop, v) {
        if (typeof prop === "string") {
          const f = fields[prop];
          if (f !== undefined) {
            writeField(t, f, v);
            return true;
          }
          if (zstSet !== null && zstSet[prop] === 1) return true;
        }
        t[prop] = v;
        return true;
      },
      has(t, prop) {
        if (typeof prop === "string") {
          if (fields[prop] !== undefined) return true;
          if (zstSet !== null && zstSet[prop] === 1) return true;
        }
        if (prop === _dag_sb || prop === _dag_so || prop === _dag_sc) return false;
        return prop in t;
      },
      ownKeys() {
        return allKeys;
      },
      getOwnPropertyDescriptor(t, prop) {
        if (typeof prop === "string") {
          const f = fields[prop];
          if (f !== undefined) {
            return { value: readField(t, f, prop), writable: true, enumerable: true, configurable: true };
          }
          if (zstSet !== null && zstSet[prop] === 1) {
            return { value: undefined, writable: true, enumerable: true, configurable: true };
          }
        }
        if (prop === _dag_sb || prop === _dag_so || prop === _dag_sc) return undefined;
        return Object.getOwnPropertyDescriptor(t, prop);
      },
      defineProperty(t, prop, desc) {
        if (typeof prop === "string") {
          const f = fields[prop];
          if (f !== undefined) {
            if ("value" in desc) writeField(t, f, desc.value);
            return true;
          }
          if (zstSet !== null && zstSet[prop] === 1) return true;
        }
        return Reflect.defineProperty(t, prop, desc);
      },
    },
  };
  byNid[nid] = spec;
  return spec;
}

globalThis.__rt.pod_init_ref = (p, dag) => {
  const v = typeof p.$o === "string" && !Object.prototype.hasOwnProperty.call(p.$b, p.$o) ? undefined : p.$b[p.$o];
  if (v !== undefined) return v;
  const fresh = globalThis.__rt._dag_init(dag, dag.length - 1);
  globalThis.__rt._set_prop(p.$b, p.$o, fresh);
  return fresh;
};

globalThis.__rt.pod_init_slot = (p, dag) => {
  if (
    p !== null && typeof p === "object" && p.$b !== undefined &&
    (typeof p.$o === "string" ? !Object.prototype.hasOwnProperty.call(p.$b, p.$o) || p.$b[p.$o] === undefined : p.$b[p.$o] === undefined)
  ) {
    globalThis.__rt._set_prop(p.$b, p.$o, globalThis.__rt._dag_init(dag, dag.length - 1));
  }
  return p;
};

const _pbv_sym = Symbol("mires.pbv");
const _pbv_st = Symbol("mires.pbvst");
const _pbv_desc = { value: undefined, writable: true, configurable: true };
let _pbv_has_map = false;
let _pbv_hdl = null;
function _pbv_cache_set(buf, st) {
  "use strict";
  if (globalThis.__rt._fast_sym) {
    try {
      buf[_pbv_sym] = st;
      return true;
    } catch (_) {
      return false;
    }
  }
  try {
    _pbv_desc.value = st;
    Object.defineProperty(buf, _pbv_sym, _pbv_desc);
    _pbv_desc.value = undefined;
    return true;
  } catch (_) {
    _pbv_desc.value = undefined;
    return false;
  }
}
function _pbv_get_hdl() {
  if (_pbv_hdl !== null) return _pbv_hdl;
  const vs = globalThis.__rt._view_sym;
  const parseIdx = globalThis.__rt._parse_idx;
  const readB = globalThis.__rt._dag_read_byte;
  const writeB = globalThis.__rt._dag_write_byte;
  const hasOwn = Object.prototype.hasOwnProperty;
  _pbv_hdl = {
    get(target, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === _fv_sym) return undefined;
      if (typeof prop === "string") {
        const st = target[_pbv_st];
        if (prop === "length") return st.single ? st.size : st.buf.length * st.size;
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const buf = st.buf;
          const size = st.size;
          const single = st.single;
          if (!single && buf[globalThis.__rt._freed] === true) {
            throw __rt.abort_error(new Error(
              "mires: this pointer names a heap block that has been freed",
            ));
          }
          const cap = single ? size : buf.length * size;
          if (idx >= cap) {
            throw __rt.abort_error(new Error(
              "mires: byte index " + idx + " is out of bounds of " + cap + "-byte scalar storage",
            ));
          }
          let elemVal, off;
          if (single) {
            elemVal = st.singleIsStr && !hasOwn.call(buf, st.key) ? undefined : buf[st.key];
            off = idx;
          } else {
            const elem = Math.floor(idx / size);
            elemVal = buf[elem];
            off = idx - elem * size;
          }
          let paths = st.paths;
          if (paths === undefined) paths = st.paths = _dag_byte_paths(st.dag, size);
          if (paths !== null) {
            if (elemVal === undefined) return undefined;
            const path = paths[off];
            let cur = elemVal;
            const last = path.length - 1;
            for (let i = 0; i < last; i++) {
              cur = cur[path[i]];
              if (cur === undefined) return undefined;
            }
            const b = cur & 255;
            return st.signed && b > 127 ? b - 256 : b;
          }
          return readB(st.dag, st.root, elemVal, off, st.signed);
        }
      }
      return Reflect.get(target, prop, receiver);
    },
    set(target, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const st = target[_pbv_st];
          const buf = st.buf;
          const size = st.size;
          const single = st.single;
          if (!single && buf[globalThis.__rt._freed] === true) {
            throw __rt.abort_error(new Error(
              "mires: this pointer names a heap block that has been freed",
            ));
          }
          const cap = single ? size : buf.length * size;
          if (idx >= cap) {
            throw __rt.abort_error(new Error(
              "mires: byte index " + idx + " is out of bounds of " + cap + "-byte scalar storage",
            ));
          }
          let elemProp, off;
          if (single) {
            elemProp = st.key;
            off = idx;
          } else {
            elemProp = Math.floor(idx / size);
            off = idx - elemProp * size;
          }
          let paths = st.paths;
          if (paths === undefined) paths = st.paths = _dag_byte_paths(st.dag, size);
          if (paths !== null) {
            let cur = single && st.singleIsStr && !hasOwn.call(buf, elemProp) ? undefined : buf[elemProp];
            if (cur !== undefined && cur !== null && typeof cur === "object") {
              const path = paths[off];
              const leafIdx = path.length - 2;
              let ok = true;
              for (let i = 0; i < leafIdx; i++) {
                cur = cur[path[i]];
                if (cur === undefined || cur === null || typeof cur !== "object") {
                  ok = false;
                  break;
                }
              }
              if (ok) {
                const b = value & 255;
                cur[path[leafIdx]] = path[leafIdx + 1] && b > 127 ? b - 256 : b;
                return true;
              }
            }
          }
          writeB(st.dag, st.root, buf, elemProp, off, value);
          return true;
        }
      }
      return Reflect.set(target, prop, value, receiver);
    },
    has(target, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const st = target[_pbv_st];
          return idx < (st.single ? st.size : st.buf.length * st.size);
        }
      }
      return Reflect.has(target, prop);
    },
  };
  return _pbv_hdl;
}

globalThis.__rt._pod_byte_view = (buf, size, dag, signed, key) => {
  const wantSigned = !!signed;
  const cached = buf[_pbv_sym];
  if (
    cached !== undefined &&
    cached.buf === buf &&
    cached.key === key &&
    cached.dag === dag &&
    cached.signed === wantSigned &&
    cached.size === size
  ) {
    return cached.view;
  }
  if (globalThis.__rt._pod_byte_views === null) globalThis.__rt._pod_byte_views = new WeakMap();
  const hasSingle = cached !== undefined && cached.buf === buf;
  let views = null;
  let cacheKey = null;
  let dagSig = undefined;
  if (hasSingle || _pbv_has_map) {
    const existingMap = globalThis.__rt._pod_byte_views.get(buf);
    if (existingMap !== undefined) {
      views = existingMap;
    } else if (hasSingle) {
      views = new Map();
      const cSig = cached.dagSig !== undefined ? cached.dagSig : (cached.dagSig = globalThis.__rt._dag_sig(cached.dag));
      const cKey = (cached.signed ? "i:" : "u:") + cached.size + (cached.key === undefined ? "" : ":k:" + cached.key) + ":" + cSig;
      views.set(cKey, cached.view);
      globalThis.__rt._pod_byte_views.set(buf, views);
      _pbv_has_map = true;
    }
    if (views !== null) {
      dagSig = globalThis.__rt._dag_sig(dag);
      cacheKey = (wantSigned ? "i:" : "u:") + size + (key === undefined ? "" : ":k:" + key) + ":" + dagSig;
      const existing = views.get(cacheKey);
      if (existing !== undefined) return existing;
    }
  }
  const st = {
    buf,
    size,
    dag,
    dagSig,
    signed: wantSigned,
    key,
    single: key !== undefined,
    singleIsStr: typeof key === "string",
    root: dag.length - 1,
    paths: undefined,
    view: null,
  };
  const target = [];
  target[_pbv_st] = st;
  _has_views = true;
  const view = new Proxy(target, _pbv_get_hdl());
  st.view = view;
  if (views !== null) {
    views.set(cacheKey, view);
  } else if (!_pbv_cache_set(buf, st)) {
    views = new Map();
    dagSig = st.dagSig = globalThis.__rt._dag_sig(dag);
    cacheKey = (wantSigned ? "i:" : "u:") + size + (key === undefined ? "" : ":k:" + key) + ":" + dagSig;
    views.set(cacheKey, view);
    globalThis.__rt._pod_byte_views.set(buf, views);
    _pbv_has_map = true;
  }
  globalThis.__rt._byte_view_of.set(view, st);
  _has_byte_views = true;
  return view;
};

globalThis.__rt.pod_byte_view = (p, size, dag, signed) => {
  globalThis.__rt._bv_enable;
  if (typeof p === "number") return p;
  if (p === null || p === undefined) return 0;
  if (p.$b === null || p.$b === undefined) return p;
  if (typeof p.$b === "number") return (p.$b + (p.$s !== undefined ? p.$o : p.$o * size)) >>> 0;
  if (_has_dangling && p.$b !== null && typeof p.$b === "object" && p.$b.length === 0 && p.$pr === undefined) {
    const da = globalThis.__rt._dangling_of.get(p.$b);
    if (da !== undefined) return (da + (typeof p.$o === "number" ? (p.$s !== undefined ? p.$o : p.$o * size) : 0)) >>> 0;
  }
  if (globalThis.__rt._unscale_refuse_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const ur = globalThis.__rt._unscale_refuse_of.get(p.$b);
    if (ur !== undefined) {
      if (ur.buf === undefined) return p;
      if (ur.isBv) {
        const slot = { $b: ur.buf, $o: ur.off + p.$o * size };
        return signed ? globalThis.__rt.byte_sign(slot, true) : slot;
      }
      return { $b: globalThis.__rt._pod_byte_view(ur.buf, size, dag, !!signed), $o: ur.off + p.$o * size };
    }
  }
  if (globalThis.__rt._element_view_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number" && p.$pr === undefined) {
    const ev = globalThis.__rt._element_view_of.get(p.$b);
    if (ev !== undefined) p = { $b: ev.buf, $o: ev.off + p.$o };
  }
  if (globalThis.__rt._pod_unbyte_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const ub = globalThis.__rt._pod_unbyte_of.get(p.$b);
    if (ub !== undefined) {
      const slot = { $b: ub.buf, $o: ub.off + p.$o * size };
      return signed ? globalThis.__rt.byte_sign(slot, true) : slot;
    }
  }
  if (globalThis.__rt._unbyte_elem_of !== null && typeof p.$o === "number" && p.$b !== null && typeof p.$b === "object" && globalThis.__rt._boxed.has(p.$b)) {
    const ue = globalThis.__rt._unbyte_elem_of.get(p.$b[0]);
    if (ue !== undefined) {
      const slot = { $b: ue.buf, $o: ue.off + p.$o * size };
      return signed ? globalThis.__rt.byte_sign(slot, true) : slot;
    }
  }
  if (typeof p.$o !== "number" || p.$f === 1) {
    const view = globalThis.__rt._pod_byte_view(p.$b, size, dag, !!signed, p.$o);
    if (p.$bo !== undefined || p.$f === 1 || p.$ps !== undefined) {
      const st = globalThis.__rt._byte_view_of.get(view);
      if (st !== undefined) _fv_update_info(st, p.$bo, p.$f === 1, p.$ps);
    }
    return { $b: view, $o: 0 };
  }
  if (p.$w !== undefined && p.$w > 0) {
    const rn = dag[dag.length - 1];
    if (Array.isArray(rn) && rn[0] === "a" && rn[3] === p.$w && rn[2] > 0 && rn[2] * rn[3] === size) {
      return {
        $b: globalThis.__rt._pod_byte_view(p.$b, rn[2], dag.slice(0, rn[1] + 1), !!signed),
        $o: p.$o * rn[2],
      };
    }
  }
  return { $b: globalThis.__rt._pod_byte_view(p.$b, size, dag, !!signed), $o: p.$o * size };
};

globalThis.__rt.pod_unbyte_view = (p, size, dag, noRetype) => {
  globalThis.__rt._bv_enable;
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      p = { $b: globalThis.__rt._w2.live_bytes(), $o: w2Addr & 0x7fffffff };
    }
  }
  if (typeof p === "number") {
    return p > 0 && p < 4096 ? globalThis.__rt._dangling(p) : p;
  }
  if (p !== null && typeof p === "object" && typeof p.$b === "number" && p.$pr === undefined) {
    const addr = (p.$b + (typeof p.$o === "number" ? p.$o : 0)) >>> 0;
    return addr > 0 && addr < 4096 ? globalThis.__rt._dangling(addr) : addr;
  }
  const fb = globalThis.__rt._extract_field_back(p);
  if (fb !== undefined) return fb;
  const root = dag.length - 1;
  if (p === null || typeof p !== "object" || p.$s !== undefined || p.$b === undefined) {
    return globalThis.__rt.unscale(
      p,
      size,
      () => globalThis.__rt._dag_init(dag, root),
      (v) => globalThis.__rt._dag_clone(dag, root, v),
    );
  }
  if (size === 1 && p.$b !== null && typeof p.$b === "object" && globalThis.__rt._pod_view_of !== null) {
    const pv = globalThis.__rt._pod_view_of.get(p.$b);
    if (pv !== undefined) {
      const pb = globalThis.__rt._blk_get(pv.buf);
      if (pb !== undefined && pb.ind1) {
        return { $b: pv.buf, $o: p.$o };
      }
    }
  }
  const bv = _has_byte_views ? globalThis.__rt._byte_view_of.get(p.$b) : undefined;
  if (
    bv !== undefined &&
    bv.dag !== undefined &&
    bv.size === size &&
    (bv.dag === dag ||
      (bv.dagSig !== undefined ? bv.dagSig : (bv.dagSig = globalThis.__rt._dag_sig(bv.dag))) === globalThis.__rt._dag_sig(dag))
  ) {
    if (bv.key !== undefined && p.$o === 0) {
      return p.$pr !== undefined
        ? { $b: bv.buf, $o: bv.key, $pr: p.$pr, $ps: p.$ps }
        : { $b: bv.buf, $o: bv.key };
    }
    if (bv.key === undefined && p.$o % size === 0) {
      return { $b: bv.buf, $o: p.$o / size };
    }
  }
  if (bv !== undefined && bv.dag !== undefined && bv.key === undefined) {
    const rn = dag[root];
    if (
      Array.isArray(rn) &&
      rn[0] === "a" &&
      rn[3] > 0 &&
      rn[2] > 0 &&
      rn[2] * rn[3] === size &&
      bv.size === rn[2] &&
      p.$o % rn[2] === 0 &&
      (bv.dagSig !== undefined ? bv.dagSig : (bv.dagSig = globalThis.__rt._dag_sig(bv.dag))) ===
        globalThis.__rt._dag_sig(dag.slice(0, rn[1] + 1))
    ) {
      return globalThis.__rt.pod_window_slot({ $b: bv.buf, $o: p.$o / rn[2] }, rn[3]);
    }
  }
  const dagSig = globalThis.__rt._dag_sig(dag);
  if (globalThis.__rt._blocks !== null) {
    if (noRetype) {
      const rawBuf = globalThis.__rt._bv !== null && p.$b !== null && typeof p.$b === "object"
        ? globalThis.__rt._bv.unwrap_buf(p.$b)
        : p.$b;
      const block = rawBuf !== null && typeof rawBuf === "object"
        ? globalThis.__rt._heap_block(rawBuf)
        : undefined;
      if (block !== undefined && block.fresh && block.es === 1) {
        block.fresh = false;
        block.zeroed = false;
      }
    } else if (size === 1) {
      const rawBuf = globalThis.__rt._bv !== null && p.$b !== null && typeof p.$b === "object"
        ? globalThis.__rt._bv.unwrap_buf(p.$b)
        : p.$b;
      const block = rawBuf !== null && typeof rawBuf === "object"
        ? globalThis.__rt._heap_block(rawBuf)
        : undefined;
      if (globalThis.__rt._rg !== null && block !== undefined && !block.fresh && typeof p.$o === "number" && (block.regions !== undefined || block.es > 1)) {
        const byteOff = (block.typed !== undefined && rawBuf !== block.typed) || p.$s !== undefined || rawBuf !== p.$b
          ? p.$o
          : p.$o * block.es;
        const regSlot = globalThis.__rt._region_get_or_create(block, rawBuf, byteOff, 1, undefined, undefined, true);
        if (regSlot !== undefined) return regSlot;
      }
      if (block !== undefined && block.es === 1) {
        if (globalThis.__rt._fresh_blks !== null && block.fresh) {
          if (block.zeroed) {
            const res = globalThis.__rt._retype(
              p,
              block,
              1,
              () => globalThis.__rt._dag_init(dag, root),
              undefined,
              (v) => globalThis.__rt._dag_clone(dag, root, v),
            );
            block.ind1 = true;
            return res;
          }
          const hasByte =
            ArrayBuffer.isView(rawBuf) ||
            (typeof p.$o === "number" && typeof rawBuf[p.$o] === "number") ||
            typeof rawBuf[0] === "number" ||
            (rawBuf.length > 0 && typeof rawBuf[rawBuf.length - 1] === "number");
          if (!hasByte) {
            block.fresh = false;
            block.ind1 = true;
            if (block.cl === undefined) {
              block.cl = (v) => globalThis.__rt._dag_clone(dag, root, v);
            }
            return rawBuf === p.$b ? p : { $b: rawBuf, $o: p.$o };
          }
        } else if (block.ind1) {
          const active = block.typed !== undefined ? block.typed : rawBuf;
          return active === p.$b ? p : { $b: active, $o: p.$o };
        } else if (block.split !== undefined && block.split.es === 1 && typeof p.$o === "number" && p.$o >= block.split.pad && p.$o <= block.split.end) {
          return { $b: block.split.buf, $o: p.$o - block.split.pad };
        } else if (block.split === undefined && typeof p.$o === "number" && p.$o >= 1) {
          const sp = globalThis.__rt._split_init(rawBuf, block, p.$o, 1, undefined, 0);
          if (sp !== undefined) return { $b: sp.buf, $o: p.$o - sp.pad };
        }
      } else if (block !== undefined && (block.fresh || block.es !== 1)) {
        return globalThis.__rt._retype(
          p,
          block,
          1,
          () => globalThis.__rt._dag_init(dag, root),
          undefined,
          (v) => globalThis.__rt._dag_clone(dag, root, v),
        );
      }
    } else {
      const block = globalThis.__rt._heap_block(p.$b);
      if (block !== undefined && (block.fresh || block.es !== 1)) {
        if (
          block.fresh &&
          block.es === 1 &&
          (block.bytes % size !== 0 ||
            (typeof p.$o === "number" && p.$o !== 0) ||
            (block.zeroed && p.$b instanceof Uint8Array))
        ) {
          block.es = 1;
          block.sk = "u8";
          block.fresh = false;
          block.zeroed = false;
        } else {
          const rn = dag[root];
          if (
            p.$s === undefined &&
            Array.isArray(rn) &&
            rn[0] === "a" &&
            rn[3] > 0 &&
            rn[2] > 0 &&
            rn[2] * rn[3] === size &&
            Array.isArray(dag[rn[1]]) &&
            dag[rn[1]][0] === "a" &&
            (block.fresh || block.es === rn[2])
          ) {
            const elemNode = rn[1];
            const elemSize = rn[2];
            const elemLen = rn[3];
            const retyped = globalThis.__rt._retype(
              p,
              block,
              elemSize,
              () => globalThis.__rt._dag_init(dag, elemNode),
              undefined,
              (v) => globalThis.__rt._dag_clone(dag, elemNode, v),
            );
            _bind_pod_unbyte_pbv(block, dag.slice(0, elemNode + 1));
            return globalThis.__rt.pod_window_slot(retyped, elemLen);
          }
          const retyped = globalThis.__rt._retype(
            p,
            block,
            size,
            () => globalThis.__rt._dag_init(dag, root),
            undefined,
            (v) => globalThis.__rt._dag_clone(dag, root, v),
          );
          _bind_pod_unbyte_pbv(block, dag);
          return retyped;
        }
      }
    }
  }
  const isFieldKey = typeof p.$o === "string" || p.$f === 1;
  let buf = isFieldKey
    ? globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps)
    : p.$b;
  let baseOff = isFieldKey ? 0 : (typeof p.$o === "number" ? p.$o : 0);
  if (globalThis.__rt._element_view_of !== null && buf !== null && typeof buf === "object") {
    const ev = globalThis.__rt._element_view_of.get(buf);
    if (ev !== undefined) {
      buf = ev.buf;
      baseOff += ev.off;
    }
  }
  if (globalThis.__rt._pod_unbytes === null) globalThis.__rt._pod_unbytes = new WeakMap();
  if (globalThis.__rt._pod_unbyte_of === null) globalThis.__rt._pod_unbyte_of = new WeakMap();
  if (globalThis.__rt._unbyte_elem_of === null) {
    const _ue = Symbol();
    globalThis.__rt._unbyte_elem_of = {
      get: (k) => (k !== null && typeof k === "object" ? k[_ue] : undefined),
      set: (k, v) => {
        if (k !== null && typeof k === "object") k[_ue] = v;
      },
    };
  }
  let views = globalThis.__rt._pod_unbytes.get(buf);
  if (views === undefined) {
    views = new Map();
    globalThis.__rt._pod_unbytes.set(buf, views);
  }
  const phase = baseOff >= 0 ? baseOff % size : ((baseOff % size) + size) % size;
  const elemOff = (baseOff - phase) / size;
  const cacheKey = phase + ":" + size + ":" + dagSig;
  let view = views.get(cacheKey);
  if (view !== undefined) return { $b: view, $o: elemOff };
  const elemCache = new Map();
  const parseIdx = globalThis.__rt._parse_idx;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  view = new Proxy([], {
    get(target, prop, receiver) {
      if (prop === vs) return 1;
      if (typeof prop === "string") {
        if (prop === "length") return Math.floor(Math.max(0, buf.length - phase) / size);
        const idx = parseIdx(prop);
        if (idx >= 0) {
          let el = elemCache.get(idx);
          if (el === undefined) {
            const at = phase + idx * size;
            el = globalThis.__rt._dag_alias(dag, root, buf, at);
            globalThis.__rt._unbyte_elem_of.set(el, { buf, off: at, size, dagSig });
            elemCache.set(idx, el);
          }
          return el;
        }
      }
      return Reflect.get(target, prop, receiver);
    },
    set(target, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const at = phase + idx * size;
          const ue = globalThis.__rt._unbyte_elem_of.get(value);
          if (ue !== undefined && ue.dagSig === dagSig && ue.size === size) {
            const srcBuf = ue.buf;
            const srcOff = ue.off;
            if (srcBuf === buf && at > srcOff && at < srcOff + size) {
              for (let k = size - 1; k >= 0; k--) buf[at + k] = srcBuf[srcOff + k];
            } else if (srcBuf !== buf || at !== srcOff) {
              for (let k = 0; k < size; k++) buf[at + k] = srcBuf[srcOff + k];
            }
            return true;
          }
          globalThis.__rt._dag_write_sub(dag, root, buf, at, value);
          return true;
        }
      }
      return Reflect.set(target, prop, value, receiver);
    },
    has(target, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return phase + (idx + 1) * size <= buf.length;
        }
      }
      return Reflect.has(target, prop);
    },
  });
  views.set(cacheKey, view);
  globalThis.__rt._pod_unbyte_of.set(view, { buf, off: phase, size });
  return { $b: view, $o: elemOff };
};
function _pod_unbyte_as_bytes(buf, size, dag, signed) {
  if (globalThis.__rt._pod_byte_views !== null) {
    return globalThis.__rt._pod_byte_view(buf, size, dag, !!signed);
  }
  const root = dag.length - 1;
  const wantSigned = !!signed;
  const parseIdx = globalThis.__rt._parse_idx;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  const view = new Proxy([], {
    get(t, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === "length") return buf.length * size;
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const el = Math.floor(idx / size);
          return globalThis.__rt._dag_read_byte(dag, root, buf[el], idx - el * size, wantSigned);
        }
      }
      return Reflect.get(t, prop, receiver);
    },
    set(t, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const el = Math.floor(idx / size);
          globalThis.__rt._dag_write_byte(dag, root, buf, el, idx - el * size, value);
          return true;
        }
      }
      return Reflect.set(t, prop, value, receiver);
    },
    has(t, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) return idx < buf.length * size;
      }
      return Reflect.has(t, prop);
    },
  });
  globalThis.__rt._byte_view_of.set(view, { buf, size, dag, signed: wantSigned });
  _has_byte_views = true;
  return view;
}
function _bind_pod_unbyte_pbv(block, dag) {
  if (block === undefined) return;
  const sig = globalThis.__rt._dag_sig(dag);
  if (block.pbv !== undefined && block.pbvSig === sig) return;
  block.pbvSig = sig;
  let uView;
  let iView;
  block.pbv = (signed) => {
    const cur = block.typed !== undefined ? block.typed : block.raw;
    if (signed) {
      if (iView === undefined || globalThis.__rt._byte_view_of.get(iView).buf !== cur) {
        iView = _pod_unbyte_as_bytes(cur, block.es, dag, true);
      }
      return iView;
    }
    if (uView === undefined || globalThis.__rt._byte_view_of.get(uView).buf !== cur) {
      uView = _pod_unbyte_as_bytes(cur, block.es, dag, false);
    }
    return uView;
  };
}

globalThis.__rt.pod_byte_array_view = (p, size, dag, signed) => {
  globalThis.__rt._bv_enable;
  if (p === null || typeof p !== "object" || p.$b === null || typeof p.$b !== "object") return p;
  if (globalThis.__rt._pod_view_of === null) globalThis.__rt._pod_view_of = new WeakMap();
  if (globalThis.__rt._pod_arr_views === null) globalThis.__rt._pod_arr_views = new WeakMap();
  const isFieldKey = typeof p.$o === "string" || p.$f === 1;
  const srcBuf = isFieldKey
    ? globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps)
    : p.$b;
  const off = isFieldKey ? 0 : p.$o;
  const wantSigned = !!signed;
  let views = globalThis.__rt._pod_arr_views.get(srcBuf);
  if (views === undefined) {
    views = new Map();
    globalThis.__rt._pod_arr_views.set(srcBuf, views);
  }
  const cacheKey = (wantSigned ? "i:" : "u:") + size + ":" + globalThis.__rt._dag_sig(dag);
  let view = views.get(cacheKey);
  if (view !== undefined) return { $b: view, $o: off };
  const ub = globalThis.__rt._pod_unbyte_of !== null ? globalThis.__rt._pod_unbyte_of.get(srcBuf) : undefined;
  const root = dag.length - 1;
  const paths = ub === undefined ? _dag_byte_paths(dag, size) : null;
  const parseIdx = globalThis.__rt._parse_idx;
  const elemCache = new Map();
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  const makeElem = (idx) => {
    let el = elemCache.get(idx);
    if (el !== undefined) return el;
    if (ub !== undefined) {
      const bbuf = wantSigned ? globalThis.__rt.byte_sign({ $b: ub.buf, $o: 0 }, true).$b : ub.buf;
      el = globalThis.__rt._element_view(bbuf, ub.off + idx * size, size, 1, true);
    } else {
      el = new Proxy([], {
        get(t, prop, r) {
          if (prop === vs) return 1;
          if (prop === "length") return size;
          if (typeof prop === "string") {
            const k = parseIdx(prop);
            if (k >= 0 && k < size) {
              if (paths !== null) {
                let cur = srcBuf[idx];
                if (cur === undefined) return undefined;
                const path = paths[k];
                const last = path.length - 1;
                for (let i = 0; i < last; i++) {
                  cur = cur[path[i]];
                  if (cur === undefined) return undefined;
                }
                const b = cur & 255;
                return wantSigned && b > 127 ? b - 256 : b;
              }
              return globalThis.__rt._dag_read_byte(dag, root, srcBuf[idx], k, wantSigned);
            }
          }
          return Reflect.get(t, prop, r);
        },
        set(t, prop, v, r) {
          if (typeof prop === "string") {
            const k = parseIdx(prop);
            if (k >= 0 && k < size) {
              if (paths !== null) {
                let cur = srcBuf[idx];
                if (cur !== undefined && cur !== null && typeof cur === "object") {
                  const path = paths[k];
                  const leafIdx = path.length - 2;
                  let ok = true;
                  for (let i = 0; i < leafIdx; i++) {
                    cur = cur[path[i]];
                    if (cur === undefined || cur === null || typeof cur !== "object") {
                      ok = false;
                      break;
                    }
                  }
                  if (ok) {
                    const b = v & 255;
                    cur[path[leafIdx]] = path[leafIdx + 1] && b > 127 ? b - 256 : b;
                    return true;
                  }
                }
              }
              globalThis.__rt._dag_write_byte(dag, root, srcBuf, idx, k, v);
              return true;
            }
          }
          return Reflect.set(t, prop, v, r);
        },
        has(t, prop) {
          if (typeof prop === "string") {
            const k = parseIdx(prop);
            if (k >= 0 && k < size) return true;
          }
          return Reflect.has(t, prop);
        },
      });
    }
    elemCache.set(idx, el);
    return el;
  };
  view = new Proxy([], {
    get(_t, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === "length") return srcBuf.length;
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return makeElem(idx);
        }
      }
      return Reflect.get(_t, prop, receiver);
    },
    set(_t, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          if (ub !== undefined) {
            const at = ub.off + idx * size;
            for (let k = 0; k < size; k++) ub.buf[at + k] = value[k] & 255;
          } else {
            for (let k = 0; k < size; k++) {
              globalThis.__rt._dag_write_byte(dag, root, srcBuf, idx, k, value[k]);
            }
          }
          return true;
        }
      }
      return Reflect.set(_t, prop, value, receiver);
    },
    has(_t, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return idx < srcBuf.length;
        }
      }
      return Reflect.has(_t, prop);
    },
  });
  views.set(cacheKey, view);
  globalThis.__rt._pod_view_of.set(view, { buf: srcBuf, arrayRows: true });
  return { $b: view, $o: off };
};

globalThis.__rt.pod_byte_array_slice = (p, size, dag, signed) => {
  const v = globalThis.__rt.pod_byte_array_view(p, size, dag, signed);
  return { $b: v.$b, $o: v.$o, $l: p.$l };
};

globalThis.__rt.pod_byte_array_ref = (obj, size, dag, signed) => {
  if (obj === null || obj === undefined || typeof obj !== "object") return obj;
  if (globalThis.__rt._unbyte_elem_of !== null) {
    const ue = globalThis.__rt._unbyte_elem_of.get(obj);
    if (ue !== undefined && ue.size === size) {
      const bbuf = signed ? globalThis.__rt.byte_sign({ $b: ue.buf, $o: 0 }, true).$b : ue.buf;
      return globalThis.__rt._element_view(bbuf, ue.off, size, 1);
    }
  }
  const slot = globalThis.__rt.pod_byte_array_view(globalThis.__rt.box(obj), size, dag, signed);
  return slot.$b[slot.$o];
};

globalThis.__rt.pod_unbyte_ref = (arr, size, dag, off) => {
  if (arr === null || arr === undefined || typeof arr !== "object") return arr;
  const slot = globalThis.__rt.pod_unbyte_view({ $b: arr, $o: off === undefined ? 0 : off }, size, dag, true);
  return slot.$b[slot.$o];
};

// DAG-driven aliasing element views for homogeneous-element zero-padding aggregates
// (e.g. `generic_array::GenericArray<i32, U4>` <-> `[i32; 4]` / `&[i32]`).
globalThis.__rt._pod_elem_views = null;
globalThis.__rt._pod_elem_view_of = null;

globalThis.__rt._pev_matches_slot = (pev, off, otherBuf, otherKey, otherOff) => {
  if (off < 0 || pev.count <= 0) return false;
  let val, rem;
  if (pev.key !== undefined) {
    if (off >= pev.count) return false;
    val = pev.buf[pev.key];
    rem = off;
  } else {
    const elem = Math.floor(off / pev.count);
    if (elem < 0 || elem >= pev.buf.length) return false;
    val = pev.buf[elem];
    rem = off - elem * pev.count;
  }
  const dag = pev.dag;
  let nid = dag.length - 1;
  while (val !== null && typeof val === "object") {
    const n = dag[nid];
    if (typeof n === "number") return false;
    if (n[0] === "a") {
      const idx = Math.floor(rem / n[2]);
      if (typeof dag[n[1]] === "number") {
        return otherKey === undefined && val === otherBuf && idx === otherOff;
      }
      rem -= idx * n[2];
      val = val[idx];
      nid = n[1];
      continue;
    }
    let next = undefined;
    for (let i = 2; i < n.length; i++) {
      const f = n[i];
      if (rem >= f[0] && rem < f[0] + f[3]) {
        if (typeof dag[f[2]] === "number") {
          return otherKey !== undefined && val === otherBuf && f[1] === otherKey;
        }
        rem -= f[0];
        val = val[f[1]];
        nid = f[2];
        next = true;
        break;
      }
    }
    if (next === undefined) return false;
  }
  return false;
};
globalThis.__rt._pod_unelems = null;
globalThis.__rt._pod_unelem_of = null;
globalThis.__rt._unelem_elem_of = null;
globalThis.__rt._pod_elem_arr_views = null;

globalThis.__rt._dag_read_elem = (dag, nid, val, off) => {
  while (true) {
    if (val === undefined) return undefined;
    const n = dag[nid];
    if (typeof n === "number") return val;
    if (n[0] === "a") {
      const idx = Math.floor(off / n[2]);
      off -= idx * n[2];
      val = val[idx];
      nid = n[1];
      continue;
    }
    let found = false;
    for (let i = 2; i < n.length; i++) {
      const f = n[i];
      if (off >= f[0] && off < f[0] + f[3]) {
        off -= f[0];
        val = val[f[1]];
        nid = f[2];
        found = true;
        break;
      }
    }
    if (!found) return undefined;
  }
};
let _dag_epaths = null;
function _dag_elem_paths(dag, count) {
  if (count <= 0 || count > 256) return null;
  if (_dag_epaths === null) _dag_epaths = new WeakMap();
  let cached = _dag_epaths.get(dag);
  if (cached !== undefined) return cached;
  const root = dag.length - 1;
  if (typeof dag[root] === "number") {
    _dag_epaths.set(dag, null);
    return null;
  }
  const paths = new Array(count);
  const stack = [];
  let filled = 0;
  const walk = (nid, baseOff) => {
    const n = dag[nid];
    if (typeof n === "number") {
      if (baseOff >= count) return false;
      paths[baseOff] = stack.slice();
      filled++;
      return true;
    }
    if (n[0] === "a") {
      const elemId = n[1], ecnt = n[2], len = n[3];
      for (let i = 0; i < len; i++) {
        stack.push(i);
        if (!walk(elemId, baseOff + i * ecnt)) return false;
        stack.pop();
      }
      return true;
    }
    for (let i = 2; i < n.length; i++) {
      const f = n[i];
      if (f[1] === "__proto__") return false;
      stack.push(f[1]);
      if (!walk(f[2], baseOff + f[0])) return false;
      stack.pop();
    }
    return true;
  };
  cached = walk(root, 0) && filled === count ? paths : null;
  _dag_epaths.set(dag, cached);
  return cached;
}

globalThis.__rt._dag_write_elem = (dag, nid, container, prop, off, value) => {
  while (true) {
    const n = dag[nid];
    if (typeof n === "number") {
      globalThis.__rt._set_prop(container, prop, value);
      return;
    }
    let cur = typeof prop === "string" && !Object.prototype.hasOwnProperty.call(container, prop) ? undefined : container[prop];
    if (cur === undefined) {
      cur = globalThis.__rt._dag_init(dag, nid);
      globalThis.__rt._set_prop(container, prop, cur);
    }
    if (n[0] === "a") {
      const idx = Math.floor(off / n[2]);
      off -= idx * n[2];
      container = cur;
      prop = idx;
      nid = n[1];
      continue;
    }
    let found = false;
    for (let i = 2; i < n.length; i++) {
      const f = n[i];
      if (off >= f[0] && off < f[0] + f[3]) {
        off -= f[0];
        container = cur;
        prop = f[1];
        nid = f[2];
        found = true;
        break;
      }
    }
    if (!found) return;
  }
};

globalThis.__rt._dag_write_sub_elem = (dag, nid, buf, baseOff, val) => {
  const n = dag[nid];
  if (typeof n === "number") {
    buf[baseOff] = val;
    return;
  }
  if (n[0] === "a") {
    const elemId = n[1], ecnt = n[2], len = n[3];
    for (let i = 0; i < len; i++) {
      globalThis.__rt._dag_write_sub_elem(dag, elemId, buf, baseOff + i * ecnt, val[i]);
    }
    return;
  }
  for (let i = 2; i < n.length; i++) {
    const f = n[i];
    globalThis.__rt._dag_write_sub_elem(dag, f[2], buf, baseOff + f[0], val[f[1]]);
  }
};

globalThis.__rt._dag_alias_elem = (dag, nid, buf, baseOff) => {
  const n = dag[nid];
  if (typeof n === "number") return buf[baseOff];
  const spec = _dag_alias_elem_spec(dag, nid);
  const t = spec.a >= 0 ? new Array(spec.a) : {};
  t[_dag_esb] = buf;
  t[_dag_eso] = baseOff;
  return new Proxy(t, spec.h);
};
const _dag_esb = Symbol();
const _dag_eso = Symbol();
const _dag_esc = Symbol();
let _dag_especs = null;
function _dag_alias_elem_spec(dag, nid) {
  if (_dag_especs === null) _dag_especs = new WeakMap();
  let byNid = _dag_especs.get(dag);
  if (byNid === undefined) {
    byNid = new Array(dag.length);
    _dag_especs.set(dag, byNid);
  }
  let spec = byNid[nid];
  if (spec !== undefined) return spec;
  const n = dag[nid];
  const tag = n[0];
  if (tag === "a") {
    const elemId = n[1], ecnt = n[2], len = n[3];
    const isLeaf = typeof dag[elemId] === "number";
    const parseIdx = globalThis.__rt._parse_idx;
    const allKeys = new Array(len + 1);
    for (let i = 0; i < len; i++) allKeys[i] = String(i);
    allKeys[len] = "length";
    const readElem = (t, i) => {
      const off = t[_dag_eso] + i * ecnt;
      if (isLeaf) return t[_dag_esb][off];
      let ch = t[_dag_esc];
      if (ch === undefined) {
        ch = new Array(len);
        t[_dag_esc] = ch;
      }
      let v = ch[i];
      if (v === undefined) {
        v = globalThis.__rt._dag_alias_elem(dag, elemId, t[_dag_esb], off);
        ch[i] = v;
      }
      return v;
    };
    const writeElem = (t, i, v) => {
      const off = t[_dag_eso] + i * ecnt;
      if (isLeaf) t[_dag_esb][off] = v;
      else globalThis.__rt._dag_write_sub_elem(dag, elemId, t[_dag_esb], off, v);
    };
    spec = {
      a: len,
      h: {
        get(t, prop, r) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) return readElem(t, i);
          }
          return Reflect.get(t, prop, r);
        },
        set(t, prop, v) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) {
              writeElem(t, i, v);
              return true;
            }
          }
          t[prop] = v;
          return true;
        },
        has(t, prop) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) return true;
          }
          if (prop === _dag_esb || prop === _dag_eso || prop === _dag_esc) return false;
          return prop in t;
        },
        ownKeys() {
          return allKeys;
        },
        getOwnPropertyDescriptor(t, prop) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) {
              return { value: readElem(t, i), writable: true, enumerable: true, configurable: true };
            }
          }
          if (prop === _dag_esb || prop === _dag_eso || prop === _dag_esc) return undefined;
          return Object.getOwnPropertyDescriptor(t, prop);
        },
        defineProperty(t, prop, desc) {
          if (typeof prop === "string") {
            const i = parseIdx(prop);
            if (i >= 0 && i < len) {
              if ("value" in desc) writeElem(t, i, desc.value);
              return true;
            }
          }
          return Reflect.defineProperty(t, prop, desc);
        },
      },
    };
    byNid[nid] = spec;
    return spec;
  }
  const isTuple = tag === "t";
  const fields = Object.create(null);
  let zstSet = null;
  const allKeys = [];
  if (!isTuple) {
    const zsts = n[1];
    if (zsts.length > 0) {
      zstSet = Object.create(null);
      for (let i = 0; i < zsts.length; i++) {
        zstSet[zsts[i]] = 1;
        allKeys.push(zsts[i]);
      }
    }
  }
  for (let i = 2; i < n.length; i++) {
    const f = n[i];
    const key = isTuple ? String(f[1]) : f[1];
    const childId = f[2];
    if (typeof dag[childId] === "number") {
      fields[key] = { t: 0, o: f[0] };
    } else {
      fields[key] = { t: 1, o: f[0], c: childId };
    }
    allKeys.push(key);
  }
  if (isTuple) allKeys.push("length");
  const readField = (t, f, prop) => {
    const off = t[_dag_eso] + f.o;
    if (f.t === 0) return t[_dag_esb][off];
    let ch = t[_dag_esc];
    if (ch === undefined) {
      ch = Object.create(null);
      t[_dag_esc] = ch;
    }
    let v = ch[prop];
    if (v === undefined) {
      v = globalThis.__rt._dag_alias_elem(dag, f.c, t[_dag_esb], off);
      ch[prop] = v;
    }
    return v;
  };
  const writeField = (t, f, v) => {
    const off = t[_dag_eso] + f.o;
    if (f.t === 0) t[_dag_esb][off] = v;
    else globalThis.__rt._dag_write_sub_elem(dag, f.c, t[_dag_esb], off, v);
  };
  spec = {
    a: isTuple ? n[1] : -1,
    h: {
      get(t, prop, r) {
        if (typeof prop === "string") {
          const f = fields[prop];
          if (f !== undefined) return readField(t, f, prop);
          if (zstSet !== null && zstSet[prop] === 1) return undefined;
        }
        return isTuple ? Reflect.get(t, prop, r) : t[prop];
      },
      set(t, prop, v) {
        if (typeof prop === "string") {
          const f = fields[prop];
          if (f !== undefined) {
            writeField(t, f, v);
            return true;
          }
          if (zstSet !== null && zstSet[prop] === 1) return true;
        }
        t[prop] = v;
        return true;
      },
      has(t, prop) {
        if (typeof prop === "string") {
          if (fields[prop] !== undefined) return true;
          if (zstSet !== null && zstSet[prop] === 1) return true;
        }
        if (prop === _dag_esb || prop === _dag_eso || prop === _dag_esc) return false;
        return prop in t;
      },
      ownKeys() {
        return allKeys;
      },
      getOwnPropertyDescriptor(t, prop) {
        if (typeof prop === "string") {
          const f = fields[prop];
          if (f !== undefined) {
            return { value: readField(t, f, prop), writable: true, enumerable: true, configurable: true };
          }
          if (zstSet !== null && zstSet[prop] === 1) {
            return { value: undefined, writable: true, enumerable: true, configurable: true };
          }
        }
        if (prop === _dag_esb || prop === _dag_eso || prop === _dag_esc) return undefined;
        return Object.getOwnPropertyDescriptor(t, prop);
      },
      defineProperty(t, prop, desc) {
        if (typeof prop === "string") {
          const f = fields[prop];
          if (f !== undefined) {
            if ("value" in desc) writeField(t, f, desc.value);
            return true;
          }
          if (zstSet !== null && zstSet[prop] === 1) return true;
        }
        return Reflect.defineProperty(t, prop, desc);
      },
    },
  };
  byNid[nid] = spec;
  return spec;
}

globalThis.__rt._pod_elem_view = (buf, count, dag, key, bo, ps) => {
  if (globalThis.__rt._pod_elem_views === null) globalThis.__rt._pod_elem_views = new WeakMap();
  if (globalThis.__rt._pod_elem_view_of === null) globalThis.__rt._pod_elem_view_of = new WeakMap();
  let views = globalThis.__rt._pod_elem_views.get(buf);
  if (views === undefined) {
    views = new Map();
    globalThis.__rt._pod_elem_views.set(buf, views);
  }
  const dagSig = globalThis.__rt._dag_sig(dag);
  const cacheKey = count + (key === undefined ? "" : ":k:" + key) + ":" + dagSig;
  let view = views.get(cacheKey);
  if (view !== undefined) {
    if (bo !== undefined) {
      const pev = globalThis.__rt._pod_elem_view_of.get(view);
      if (pev !== undefined && pev.bo === undefined) {
        pev.bo = bo;
        if (ps !== undefined) pev.ps = ps;
      }
    }
    return view;
  }
  const single = key !== undefined;
  const singleIsStr = typeof key === "string";
  const root = dag.length - 1;
  const readE = globalThis.__rt._dag_read_elem;
  const writeE = globalThis.__rt._dag_write_elem;
  const paths = _dag_elem_paths(dag, count);
  const parseIdx = globalThis.__rt._parse_idx;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  view = new Proxy([], {
    get(target, prop, receiver) {
      if (prop === vs) return 1;
      if (typeof prop === "string") {
        if (prop === "length") return single ? count : buf.length * count;
        const idx = parseIdx(prop);
        if (idx >= 0) {
          if (!single && buf[globalThis.__rt._freed] === true) {
            throw __rt.abort_error(new Error(
              "mires: this pointer names a heap block that has been freed",
            ));
          }
          const cap = single ? count : buf.length * count;
          if (idx >= cap) return undefined;
          let elemVal, off;
          if (single) {
            elemVal = singleIsStr && !Object.prototype.hasOwnProperty.call(buf, key) ? undefined : buf[key];
            off = idx;
          } else {
            const elem = Math.floor(idx / count);
            elemVal = buf[elem];
            off = idx - elem * count;
          }
          if (paths !== null) {
            if (elemVal === undefined) return undefined;
            const path = paths[off];
            let cur = elemVal;
            for (let i = 0; i < path.length; i++) {
              cur = cur[path[i]];
              if (cur === undefined) return undefined;
            }
            return cur;
          }
          return readE(dag, root, elemVal, off);
        }
      }
      return Reflect.get(target, prop, receiver);
    },
    set(target, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          if (!single && buf[globalThis.__rt._freed] === true) {
            throw __rt.abort_error(new Error(
              "mires: this pointer names a heap block that has been freed",
            ));
          }
          let elemProp, off;
          if (single) {
            elemProp = key;
            off = idx;
          } else {
            elemProp = Math.floor(idx / count);
            off = idx - elemProp * count;
          }
          if (paths !== null) {
            let cur = single && singleIsStr && !Object.prototype.hasOwnProperty.call(buf, elemProp) ? undefined : buf[elemProp];
            if (cur !== undefined && cur !== null && typeof cur === "object") {
              const path = paths[off];
              const leafIdx = path.length - 1;
              let ok = true;
              for (let i = 0; i < leafIdx; i++) {
                cur = cur[path[i]];
                if (cur === undefined || cur === null || typeof cur !== "object") {
                  ok = false;
                  break;
                }
              }
              if (ok) {
                cur[path[leafIdx]] = value;
                return true;
              }
            }
          }
          writeE(dag, root, buf, elemProp, off, value);
          return true;
        }
      }
      return Reflect.set(target, prop, value, receiver);
    },
    has(target, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return idx < (single ? count : buf.length * count);
        }
      }
      return Reflect.has(target, prop);
    },
  });
  views.set(cacheKey, view);
  globalThis.__rt._pod_elem_view_of.set(view, {
    buf,
    count,
    dag,
    dagSig,
    key,
    bo,
    ps,
    p0: paths !== null && paths.length > 0 ? paths[0] : null,
  });
  return view;
};

globalThis.__rt.pod_elem_view = (p, count, dag, elemOff) => {
  const add = elemOff || 0;
  if (typeof p === "number") return p;
  if (p === null || p === undefined) return 0;
  if (typeof p.$b === "number") return p;
  if (globalThis.__rt._element_view_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number" && p.$pr === undefined) {
    const ev = globalThis.__rt._element_view_of.get(p.$b);
    if (ev !== undefined) p = { $b: ev.buf, $o: ev.off + p.$o };
  }
  if (globalThis.__rt._pod_unelem_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const ub = globalThis.__rt._pod_unelem_of.get(p.$b);
    if (ub !== undefined) {
      return { $b: ub.buf, $o: ub.off + p.$o * count + add };
    }
  }
  if (globalThis.__rt._unelem_elem_of !== null && typeof p.$o === "number" && p.$b !== null && typeof p.$b === "object" && globalThis.__rt._boxed.has(p.$b)) {
    const ue = globalThis.__rt._unelem_elem_of.get(p.$b[0]);
    if (ue !== undefined) {
      return { $b: ue.buf, $o: ue.off + p.$o * count + add };
    }
  }
  if (
    count === 1 &&
    add === 0 &&
    p.$s === undefined &&
    p.$w === undefined &&
    (typeof p.$o !== "number" || p.$f === 1) &&
    p.$b !== null &&
    typeof p.$b === "object"
  ) {
    let nid = dag.length - 1;
    let node = dag[nid];
    if (Array.isArray(node) && node[0] === "s" && node.length === 3 && node[2][0] === 0 && node[2][3] === 1) {
      let cur = p.$b[p.$o];
      if (cur !== null && typeof cur === "object") {
        const f0 = node[2];
        const next0 = f0[2];
        if (typeof dag[next0] === "number") {
          return { $b: cur, $o: f0[1], $pr: p };
        }
        let prev = { $b: cur, $o: f0[1], $pr: p };
        cur = cur[f0[1]];
        nid = next0;
        while (cur !== null && typeof cur === "object") {
          node = dag[nid];
          if (!Array.isArray(node) || node[0] !== "s" || node.length !== 3 || node[2][0] !== 0 || node[2][3] !== 1) {
            break;
          }
          const f = node[2];
          const next = f[2];
          if (typeof dag[next] === "number") {
            return { $b: cur, $o: f[1], $pr: prev };
          }
          prev = { $b: cur, $o: f[1], $pr: prev };
          cur = cur[f[1]];
          nid = next;
        }
      }
    }
  }
  if (p.$pr !== undefined) {
    const view = globalThis.__rt._pod_elem_view(p.$b, count, dag, p.$o, p.$bo, p.$ps);
    return add === 0 ? { $b: view, $o: 0, $pr: p.$pr, $ps: p.$ps } : { $b: view, $o: add };
  }
  if (typeof p.$o !== "number" || p.$f === 1) {
    return { $b: globalThis.__rt._pod_elem_view(p.$b, count, dag, p.$o, p.$bo, p.$ps), $o: add };
  }
  return { $b: globalThis.__rt._pod_elem_view(p.$b, count, dag), $o: p.$o * count + add };
};

globalThis.__rt.pod_unelem_view = (p, count, dag) => {
  if (typeof p === "number") {
    return p > 0 && p < 4096 ? globalThis.__rt._dangling(p) : p;
  }
  if (p !== null && typeof p === "object" && typeof p.$b === "number" && p.$pr === undefined) {
    const addr = (p.$b + (typeof p.$o === "number" ? p.$o : 0)) >>> 0;
    return addr > 0 && addr < 4096 ? globalThis.__rt._dangling(addr) : addr;
  }
  if (p === null || typeof p !== "object" || p.$b === undefined) return p;
  if (count === 1 && typeof p.$o === "string" && p.$pr !== undefined) {
    let nid = dag.length - 1;
    let node = dag[nid];
    if (Array.isArray(node) && node[0] === "s" && node.length === 3 && node[2][0] === 0 && node[2][3] === 1) {
      const f0 = node[2];
      if (typeof dag[f0[2]] === "number") {
        if (p.$o === f0[1]) return p.$pr;
      } else {
        const keys = [f0[1]];
        nid = f0[2];
        while (true) {
          node = dag[nid];
          if (!Array.isArray(node) || node[0] !== "s" || node.length !== 3 || node[2][0] !== 0 || node[2][3] !== 1) {
            keys.length = 0;
            break;
          }
          keys.push(node[2][1]);
          nid = node[2][2];
          if (typeof dag[nid] === "number") break;
        }
        if (keys.length > 0) {
          let cur = p;
          let ok = true;
          for (let i = keys.length - 1; i >= 0; i--) {
            if (cur === null || typeof cur !== "object" || cur.$o !== keys[i] || cur.$pr === undefined) {
              ok = false;
              break;
            }
            cur = cur.$pr;
          }
          if (ok) return cur;
        }
      }
    }
  }
  const dagSig = globalThis.__rt._dag_sig(dag);
  if (globalThis.__rt._pod_elem_view_of !== null) {
    const ev = globalThis.__rt._pod_elem_view_of.get(p.$b);
    if (ev !== undefined && ev.dagSig === dagSig && ev.count === count) {
      if (ev.key !== undefined && p.$o === 0) {
        return p.$pr !== undefined
          ? { $b: ev.buf, $o: ev.key, $pr: p.$pr, $ps: p.$ps }
          : { $b: ev.buf, $o: ev.key };
      }
      if (ev.key === undefined && p.$o % count === 0) return { $b: ev.buf, $o: p.$o / count };
    }
  }
  const isFieldKey = typeof p.$o === "string" || p.$f === 1;
  let buf = isFieldKey
    ? globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps)
    : p.$b;
  let baseOff = isFieldKey ? 0 : (typeof p.$o === "number" ? p.$o : 0);
  if (globalThis.__rt._element_view_of !== null && buf !== null && typeof buf === "object") {
    const ev = globalThis.__rt._element_view_of.get(buf);
    if (ev !== undefined) {
      buf = ev.buf;
      baseOff += ev.off;
    }
  }
  if (globalThis.__rt._pod_unelems === null) globalThis.__rt._pod_unelems = new WeakMap();
  if (globalThis.__rt._pod_unelem_of === null) globalThis.__rt._pod_unelem_of = new WeakMap();
  if (globalThis.__rt._unelem_elem_of === null) {
    const _uee = Symbol();
    globalThis.__rt._unelem_elem_of = {
      get: (k) => (k !== null && typeof k === "object" ? k[_uee] : undefined),
      set: (k, v) => {
        if (k !== null && typeof k === "object") k[_uee] = v;
      },
    };
  }
  let views = globalThis.__rt._pod_unelems.get(buf);
  if (views === undefined) {
    views = new Map();
    globalThis.__rt._pod_unelems.set(buf, views);
  }
  const phase = baseOff >= 0 ? baseOff % count : ((baseOff % count) + count) % count;
  const elemOff = (baseOff - phase) / count;
  const cacheKey = phase + ":" + count + ":" + dagSig;
  let view = views.get(cacheKey);
  if (view !== undefined) return { $b: view, $o: elemOff };
  const root = dag.length - 1;
  const elemCache = new Map();
  const parseIdx = globalThis.__rt._parse_idx;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  view = new Proxy([], {
    get(target, prop, receiver) {
      if (prop === vs) return 1;
      if (typeof prop === "string") {
        if (prop === "length") return Math.floor(Math.max(0, buf.length - phase) / count);
        const idx = parseIdx(prop);
        if (idx >= 0) {
          let el = elemCache.get(idx);
          if (el === undefined) {
            const at = phase + idx * count;
            el = globalThis.__rt._dag_alias_elem(dag, root, buf, at);
            globalThis.__rt._unelem_elem_of.set(el, { buf, off: at, count, dagSig });
            elemCache.set(idx, el);
          }
          return el;
        }
      }
      return Reflect.get(target, prop, receiver);
    },
    set(target, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          const at = phase + idx * count;
          const ue = globalThis.__rt._unelem_elem_of.get(value);
          if (ue !== undefined && ue.dagSig === dagSig && ue.count === count) {
            const srcBuf = ue.buf;
            const srcOff = ue.off;
            if (srcBuf === buf && at > srcOff && at < srcOff + count) {
              for (let k = count - 1; k >= 0; k--) buf[at + k] = srcBuf[srcOff + k];
            } else if (srcBuf !== buf || at !== srcOff) {
              for (let k = 0; k < count; k++) buf[at + k] = srcBuf[srcOff + k];
            }
            return true;
          }
          globalThis.__rt._dag_write_sub_elem(dag, root, buf, at, value);
          return true;
        }
      }
      return Reflect.set(target, prop, value, receiver);
    },
    has(target, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return phase + (idx + 1) * count <= buf.length;
        }
      }
      return Reflect.has(target, prop);
    },
  });
  views.set(cacheKey, view);
  globalThis.__rt._pod_unelem_of.set(view, { buf, off: phase, count });
  return { $b: view, $o: elemOff };
};

globalThis.__rt.pod_elem_array_view = (p, count, dag) => {
  if (p === null || typeof p !== "object" || p.$b === null || typeof p.$b !== "object") return p;
  if (globalThis.__rt._pod_view_of === null) globalThis.__rt._pod_view_of = new WeakMap();
  if (globalThis.__rt._pod_elem_arr_views === null) globalThis.__rt._pod_elem_arr_views = new WeakMap();
  const isFieldKey = typeof p.$o === "string" || p.$f === 1;
  const srcBuf = isFieldKey
    ? globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps)
    : p.$b;
  const off = isFieldKey ? 0 : p.$o;
  let views = globalThis.__rt._pod_elem_arr_views.get(srcBuf);
  if (views === undefined) {
    views = new Map();
    globalThis.__rt._pod_elem_arr_views.set(srcBuf, views);
  }
  const cacheKey = count + ":" + globalThis.__rt._dag_sig(dag);
  let view = views.get(cacheKey);
  if (view !== undefined) return { $b: view, $o: off };
  const ub = globalThis.__rt._pod_unelem_of !== null ? globalThis.__rt._pod_unelem_of.get(srcBuf) : undefined;
  const root = dag.length - 1;
  const paths = ub === undefined ? _dag_elem_paths(dag, count) : null;
  const parseIdx = globalThis.__rt._parse_idx;
  const elemCache = new Map();
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  const makeElem = (idx) => {
    let el = elemCache.get(idx);
    if (el !== undefined) return el;
    if (ub !== undefined) {
      el = globalThis.__rt._element_view(ub.buf, ub.off + idx * count, count, undefined, true);
    } else {
      el = new Proxy([], {
        get(t, prop, r) {
          if (prop === vs) return 1;
          if (prop === "length") return count;
          if (typeof prop === "string") {
            const k = parseIdx(prop);
            if (k >= 0 && k < count) {
              if (paths !== null) {
                let cur = srcBuf[idx];
                if (cur === undefined) return undefined;
                const path = paths[k];
                for (let i = 0; i < path.length; i++) {
                  cur = cur[path[i]];
                  if (cur === undefined) return undefined;
                }
                return cur;
              }
              return globalThis.__rt._dag_read_elem(dag, root, srcBuf[idx], k);
            }
          }
          return Reflect.get(t, prop, r);
        },
        set(t, prop, v, r) {
          if (typeof prop === "string") {
            const k = parseIdx(prop);
            if (k >= 0 && k < count) {
              if (paths !== null) {
                let cur = srcBuf[idx];
                if (cur !== undefined && cur !== null && typeof cur === "object") {
                  const path = paths[k];
                  const leafIdx = path.length - 1;
                  let ok = true;
                  for (let i = 0; i < leafIdx; i++) {
                    cur = cur[path[i]];
                    if (cur === undefined || cur === null || typeof cur !== "object") {
                      ok = false;
                      break;
                    }
                  }
                  if (ok) {
                    cur[path[leafIdx]] = v;
                    return true;
                  }
                }
              }
              globalThis.__rt._dag_write_elem(dag, root, srcBuf, idx, k, v);
              return true;
            }
          }
          return Reflect.set(t, prop, v, r);
        },
        has(t, prop) {
          if (typeof prop === "string") {
            const k = parseIdx(prop);
            if (k >= 0 && k < count) return true;
          }
          return Reflect.has(t, prop);
        },
      });
    }
    elemCache.set(idx, el);
    return el;
  };
  view = new Proxy([], {
    get(_t, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === "length") return srcBuf.length;
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return makeElem(idx);
        }
      }
      return Reflect.get(_t, prop, receiver);
    },
    set(_t, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          if (ub !== undefined) {
            const at = ub.off + idx * count;
            for (let k = 0; k < count; k++) ub.buf[at + k] = value[k];
          } else {
            for (let k = 0; k < count; k++) {
              globalThis.__rt._dag_write_elem(dag, root, srcBuf, idx, k, value[k]);
            }
          }
          return true;
        }
      }
      return Reflect.set(_t, prop, value, receiver);
    },
    has(_t, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return idx < srcBuf.length;
        }
      }
      return Reflect.has(_t, prop);
    },
  });
  views.set(cacheKey, view);
  globalThis.__rt._pod_view_of.set(view, { buf: srcBuf, arrayRows: true });
  return { $b: view, $o: off };
};

globalThis.__rt.pod_elem_array_slice = (p, count, dag) => {
  const v = globalThis.__rt.pod_elem_array_view(p, count, dag);
  return { $b: v.$b, $o: v.$o, $l: p.$l };
};

globalThis.__rt.pod_elem_array_ref = (obj, count, dag) => {
  if (obj === null || obj === undefined || typeof obj !== "object") return obj;
  if (globalThis.__rt._unelem_elem_of !== null) {
    const ue = globalThis.__rt._unelem_elem_of.get(obj);
    if (ue !== undefined && ue.count === count) {
      return globalThis.__rt._element_view(ue.buf, ue.off, count);
    }
  }
  const slot = globalThis.__rt.pod_elem_array_view(globalThis.__rt.box(obj), count, dag);
  return slot.$b[slot.$o];
};

globalThis.__rt.pod_unelem_ref = (arr, count, dag) => {
  if (arr === null || arr === undefined || typeof arr !== "object") return arr;
  const slot = globalThis.__rt.pod_unelem_view({ $b: arr, $o: 0 }, count, dag);
  return slot.$b[0];
};

// Uninitialized stack scratch buffer cast (e.g. `core::slice::rotate`'s
// `MaybeUninit::<([usize; 32], [T; 0])>::uninit().as_mut_ptr() as *mut T`).
// Lazily allocates and memoizes a typed scratch buffer when the underlying slot is uninitialized,
// and falls back to the normal initialized cast (or refuses) if the slot holds a real value.
globalThis.__rt._uninit_scratch = null;
globalThis.__rt._uninit_owner = null;
globalThis.__rt.uninit_cast = (p, fromSize, toSize, fallback) => {
  if (p !== null && typeof p === "object" && p.$b !== undefined) {
    const held = p.$b[p.$o];
    let isUninit = held === undefined;
    if (!isUninit && Array.isArray(held)) {
      isUninit = true;
      for (let i = 0; i < held.length; i++) {
        if (held[i] !== undefined) { isUninit = false; break; }
      }
    }
    if (isUninit) {
      if (globalThis.__rt._uninit_scratch === null) globalThis.__rt._uninit_scratch = new WeakMap();
      let byOff = globalThis.__rt._uninit_scratch.get(p.$b);
      if (byOff === undefined) {
        byOff = new Map();
        globalThis.__rt._uninit_scratch.set(p.$b, byOff);
      }
      const key = p.$o + ":" + toSize;
      let scratch = byOff.get(key);
      if (scratch === undefined) {
        const cap = toSize > 0 ? Math.floor(fromSize / toSize) : 0;
        scratch = new Array(cap);
        byOff.set(key, scratch);
        if (toSize === 1 && fromSize > 1) {
          if (globalThis.__rt._uninit_owner === null) globalThis.__rt._uninit_owner = new WeakMap();
          globalThis.__rt._uninit_owner.set(scratch, { buf: p.$b, off: p.$o, size: fromSize });
        }
      }
      return { $b: scratch, $o: 0 };
    }
  }
  if (typeof fallback === "function") return fallback(p);
  throw __rt.abort_error(new Error(
    "mires: cannot reinterpret an initialized " + fromSize +
      "-byte aggregate pointer as a " + toSize + "-byte element pointer",
  ));
};

// unscale(p, size, mk): turns a byte-granular pointer into a slot over
// `size`-wide elements. Two very different pointers reach it.
//
// A **scaled slot** is a byte offset view an `as *const u8` cast made over a
// buffer that already holds `sc`-byte elements, and unscaling it is re-keying
// the offset. It answers only at the scale the view was made with, and only for
// an offset that lands on an element -- which is what makes an aligned
// `byte_add` honest rather than silently wrong. A pointer into a buffer that is
// bytes all the way down has no `sc` and no element holding the `size` bytes
// the cast asks for: that is byte punning, which this model cannot express.
//
// A **heap block** is the other, and it is where a `Vec` is born. The block
// comes back from `alloc` byte granular because a `Layout` is bytes, and the
// very next thing every allocation does is cast it to the type it was made for.
// So the first such cast *retypes* the block: its length becomes the element
// count the byte capacity buys, and its element size is recorded. That is sound
// because the bytes are uninitialized -- there is nothing in them to lose --
// and it is the only moment at which it is, so a block that has already been
// retyped may only be asked for the size it already has.
//
// `mk` is how a *zeroed* block is filled once retyped: only the compiler knows
// what a zero element of the target type looks like, so the cast hands over a
// factory for one (`alloc_support::zero_factory`), or `null` when it cannot
// spell one.
globalThis.__rt._unscale_refuse_of = null;
globalThis.__rt._unscale_refuse_view = (buf, off, size, origScale, isBv, msg, pv, po) => {
  if (globalThis.__rt._unscale_refuse_of === null) {
    globalThis.__rt._unscale_refuse_of = new WeakMap();
  }
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  _has_exotic_blocks = true;
  const refuse = () => {
    throw __rt.abort_error(new Error(
      msg !== undefined
        ? msg
        : origScale !== undefined
        ? "mires: this pointer is a byte view of " + origScale +
            "-byte elements, not of " + size + "-byte ones"
        : "mires: this pointer is not a byte view of " + size +
            "-byte elements, so it cannot be cast back to one",
    ));
  };
  const view = new Proxy({}, {
    get(_t, prop, receiver) {
      if (prop === vs) return 1;
      if (typeof prop === "string") {
        const idx = Number(prop);
        if (Number.isInteger(idx) && String(idx) === prop) refuse();
      }
      return Reflect.get(_t, prop, receiver);
    },
    set(_t, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = Number(prop);
        if (Number.isInteger(idx) && String(idx) === prop) refuse();
      }
      return Reflect.set(_t, prop, value, receiver);
    },
  });
  globalThis.__rt._unscale_refuse_of.set(view, { buf, off, size, origScale, isBv, msg, pv, po });
  return view;
};

globalThis.__rt.unscale = (p, size, mk, cl, tfp) => {
  if (globalThis.__rt._bv !== null) return _unscale_slow(p, size, mk, cl, tfp);
  if (
    globalThis.__rt._blocks !== null &&
    p !== null && typeof p === "object" &&
    p.$s === undefined && p.$fp === undefined &&
    typeof p.$o === "number" && p.$o >= 0 &&
    p.$b !== null && typeof p.$b === "object"
  ) {
    const block = globalThis.__rt._heap_block(p.$b);
    if (block !== undefined) {
      if (
        block.es === size && !block.fresh && block.typed === undefined && p.$o === 0 &&
        (cl === undefined || block.cl !== undefined) &&
        !(globalThis.__rt._region_of !== null && block.regions !== undefined)
      ) {
        return p;
      }
      return globalThis.__rt._retype(p, block, size, mk, undefined, cl);
    }
  }
  return _unscale_slow(p, size, mk, cl, tfp);
};
function _unscale_slow(p, size, mk, cl, tfp) {
  if (typeof p === "function") return p;
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p, size);
  }
  // The way back for an address, which [`scale`] let through unchanged --
  // except for the one address that is not an address. See `_dangling`.
  if (typeof p === "number") {
    if (
      globalThis.__rt._w2 !== null &&
      globalThis.__rt._w2.active &&
      (p | 0) < 0
    ) {
      return size === 1
        ? { $b: globalThis.__rt._w2.live_bytes(), $o: p & 0x7fffffff }
        : (p >>> 0);
    }
    return p > 0 && p < 4096 ? globalThis.__rt._dangling(p) : p;
  }
  if (p !== null && typeof p === "object" && typeof p.$b === "number" && p.$pr === undefined) {
    const addr = (p.$b + (typeof p.$o === "number" ? p.$o : 0)) >>> 0;
    if (
      globalThis.__rt._w2 !== null &&
      globalThis.__rt._w2.active &&
      (addr | 0) < 0
    ) {
      return size === 1
        ? { $b: globalThis.__rt._w2.live_bytes(), $o: addr & 0x7fffffff }
        : addr;
    }
    if (addr > 0 && addr < 4096) return globalThis.__rt._dangling(addr);
    if (globalThis.__rt._live_addrs !== null && addr >= 4096) {
      const resolved = globalThis.__rt.resolve_addr(addr, size);
      if (typeof resolved === "object" && resolved !== null) p = resolved;
      else return addr;
    } else return addr;
  }
  if (p === null || typeof p !== "object") {
    throw __rt.abort_error(new Error(
      "mires: this pointer is not a byte view of " + size +
        "-byte elements, so it cannot be cast back to one",
    ));
  }
  const fb = globalThis.__rt._extract_field_back(p);
  if (fb !== undefined) return fb;
  if (globalThis.__rt._op !== null && p.$s !== undefined) {
    if (p.$s === size && tfp !== undefined && globalThis.__rt._fm_of !== null) {
      const fmHit = globalThis.__rt._resolve_fm(p, size, tfp);
      if (fmHit !== undefined) return fmHit;
    }
    if (p.$s !== size) {
      if (globalThis.__rt._fm_of !== null) {
        const fmHit = globalThis.__rt._resolve_fm(p, size);
        if (fmHit !== undefined) return fmHit;
      }
      if (p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
        const buf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(p.$b) : p.$b;
        if (globalThis.__rt._blocks !== null) {
          const blk = globalThis.__rt._heap_block(buf);
          if (blk !== undefined && !blk.fresh && blk.es === p.$s && blk.es > 1 && p.$o >= blk.es && blk.regions === undefined) {
            if (blk.split !== undefined && blk.split.tail === true) {
              const sp = blk.split;
              if (sp.es === size && p.$o >= sp.pad && p.$o <= sp.end && (p.$o - sp.pad) % size === 0) {
                if (cl !== undefined && sp.cl === undefined) sp.cl = cl;
                return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
              }
            } else if (blk.split === undefined) {
              const act = blk.typed !== undefined ? blk.typed : buf;
              const sp = globalThis.__rt._split_init(act, blk, p.$o, size, cl, 0);
              if (sp !== undefined) return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
            }
          }
          if (globalThis.__rt._rg !== null && blk !== undefined && !blk.fresh) {
            const regSlot = globalThis.__rt._region_get_or_create(blk, buf, p.$o, size, undefined, cl);
            if (regSlot !== undefined) return regSlot;
          }
        }
        return { $b: globalThis.__rt._unscale_refuse_view(buf, p.$o, size, p.$s), $o: 0 };
      }
      throw __rt.abort_error(new Error(
        "mires: this pointer is a byte view of " + p.$s +
          "-byte elements, not of " + size + "-byte ones",
      ));
    }
    if (p.$o % size !== 0) {
      const buf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(p.$b) : p.$b;
      if (buf !== null && typeof buf === "object" && typeof p.$o === "number") {
        return {
          $b: globalThis.__rt._unscale_refuse_view(
            buf,
            p.$o,
            size,
            p.$s,
            false,
            "mires: byte offset " + p.$o + " is not a multiple of " + size + ", so it does not name an element",
          ),
          $o: 0,
        };
      }
      throw __rt.abort_error(new Error(
        "mires: byte offset " + p.$o + " is not a multiple of " +
          size + ", so it does not name an element",
      ));
    }
    if (p.$pv !== undefined) {
      if (p.$o !== p.$po) {
        if (p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
          return {
            $b: globalThis.__rt._unscale_refuse_view(
              p.$b,
              p.$o,
              size,
              p.$s,
              false,
              "mires: a byte offset moved outside its zero-offset aggregate field",
              p.$pv,
              p.$po,
            ),
            $o: 0,
          };
        }
        throw __rt.abort_error(new Error(
          "mires: a byte offset moved outside its zero-offset aggregate field",
        ));
      }
      return p.$pv;
    }
    const buf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(p.$b) : p.$b;
    const off = p.$o / size;
    if (off !== 0) {
      const blk = globalThis.__rt._blk_get(buf);
      if (blk === undefined || blk.es !== size) {
        return { $b: buf, $o: off, $es: size };
      }
    }
    return { $b: buf, $o: off };
  }
  if (globalThis.__rt._blocks !== null) {
    if (globalThis.__rt._bv === null) {
      const block = globalThis.__rt._heap_block(p.$b);
      if (block !== undefined) {
        if (
          block.es === size && !block.fresh && block.typed === undefined && p.$o === 0 &&
          (cl === undefined || block.cl !== undefined) &&
          !(globalThis.__rt._region_of !== null && block.regions !== undefined)
        ) {
          return p;
        }
        return globalThis.__rt._retype(p, block, size, mk, undefined, cl);
      }
    } else {
      const rawBuf = globalThis.__rt._bv.unwrap_buf(p.$b);
      const block = globalThis.__rt._heap_block(rawBuf);
      if (block !== undefined) return globalThis.__rt._retype(p, block, size, mk, undefined, cl);
    }
  }
  if (p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    if (globalThis.__rt._opaque_bytes !== null) {
      const oBuf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(p.$b) : p.$b;
      const oMap = globalThis.__rt._opaque_bytes.get(oBuf);
      if (oMap !== undefined) {
        const tok = oMap.get(p.$o);
        if (tok !== undefined && tok.es === size) {
          return { $b: [tok.val], $o: 0 };
        }
      }
    }
    if (globalThis.__rt._uninit_owner !== null && p.$o === 0) {
      const own = globalThis.__rt._uninit_owner.get(p.$b);
      if (own !== undefined && own.size === size) {
        let untouched = true;
        for (let i = 0; i < p.$b.length; i++) {
          if (p.$b[i] !== undefined) { untouched = false; break; }
        }
        if (untouched) return { $b: own.buf, $o: own.off };
      }
    }
    return { $b: globalThis.__rt._unscale_refuse_view(p.$b, p.$o, size), $o: 0 };
  }
  throw __rt.abort_error(new Error(
    "mires: this pointer is not a byte view of " + size +
      "-byte elements, so it cannot be cast back to one",
  ));
}

// The scalar-only extension of `unscale`. Keeping this as a separate runtime member means an
// ordinary allocation cast does not pull the byte-decoding/accessor implementation into a
// minimal shim. Fresh heap blocks retain allocation retyping; initialized byte storage gets
// an aliasing view, including when its capacity is not a multiple of the word size.
globalThis.__rt.unscale_scalar = (p, size, mk, kind, tfp) => {
  if (
    globalThis.__rt._blocks !== null &&
    p !== null && typeof p === "object" &&
    p.$s === undefined && p.$fp === undefined && p.$bo === undefined &&
    typeof p.$o === "number" && p.$o >= 0 &&
    p.$b !== null && typeof p.$b === "object"
  ) {
    const block = globalThis.__rt._heap_block(p.$b);
    if (block !== undefined && block.typed === undefined && block.hdr === undefined) {
      if (globalThis.__rt._region_of !== null && block.regions !== undefined) {
        return _unscale_scalar_slow(p, size, mk, kind, tfp);
      }
      if (block.es === 1 && !block.fresh) {
        const phase = p.$o % size;
        if (phase === 0) {
          if (block.svk === kind && block.sv !== undefined) return { $b: block.sv, $o: p.$o / size };
          if (block.svk2 === kind && block.sv2 !== undefined) return { $b: block.sv2, $o: p.$o / size };
        } else if (block.svk === kind && block.svp !== undefined) {
          const pv = block.svp[phase];
          if (pv !== undefined) return { $b: pv, $o: (p.$o - phase) / size };
        } else if (block.svk2 === kind && block.svp2 !== undefined) {
          const pv = block.svp2[phase];
          if (pv !== undefined) return { $b: pv, $o: (p.$o - phase) / size };
        }
      }
      if (block.es === size && !block.fresh && p.$o === 0 && (globalThis.__rt._bv === null || block.sk === kind)) {
        return p;
      }
    }
  }
  return _unscale_scalar_slow(p, size, mk, kind, tfp);
};
function _unscale_scalar_slow(p, size, mk, kind, tfp) {
  if (typeof p === "function") return p;
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      return globalThis.__rt._scalar_view(
        { $b: globalThis.__rt._w2.live_bytes(), $o: w2Addr & 0x7fffffff },
        size,
        kind,
      );
    }
  }
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p, size);
  }
  if (p !== null && typeof p === "object") {
    const fb = globalThis.__rt._extract_field_back(p);
    if (fb !== undefined) return fb;
  }
  if (p !== null && typeof p === "object" && p.$s === undefined && typeof p.$b !== "number") {
    if (globalThis.__rt._bv !== null) {
      if (globalThis.__rt._blocks !== null && typeof p.$o === "number") {
        const rawBuf = globalThis.__rt._bv.unwrap_buf(p.$b);
        if (rawBuf !== p.$b) {
          const rawBlk = globalThis.__rt._heap_block(rawBuf);
          if (rawBlk !== undefined && !rawBlk.fresh && rawBlk.es > 1 && p.$o >= rawBlk.es) {
            if (rawBlk.split !== undefined && rawBlk.split.tail === true) {
              const sp = rawBlk.split;
              if (sp.es === size && p.$o >= sp.pad && p.$o <= sp.end && (p.$o - sp.pad) % size === 0) {
                return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
              }
            } else if (rawBlk.split === undefined) {
              const act = rawBlk.typed !== undefined ? rawBlk.typed : rawBuf;
              const sp = globalThis.__rt._split_init(act, rawBlk, p.$o, size, undefined, 0);
              if (sp !== undefined) return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
            }
          }
        }
      }
      const hit = globalThis.__rt._bv.unscale_scalar(p, size, mk, kind, globalThis.__rt._scalar_view);
      if (hit !== undefined) return hit;
    }
    if (globalThis.__rt._blocks !== null) {
      const block = globalThis.__rt._heap_block(p.$b);
      if (globalThis.__rt._region_of !== null && block !== undefined && block.regions !== undefined && typeof p.$o === "number") {
        const regSlot = globalThis.__rt._region_get_or_create(block, p.$b, p.$o, size, kind, undefined, undefined, undefined, globalThis.__rt._scalar_view);
        if (regSlot !== undefined) return regSlot;
      }
      if (block !== undefined && block.es === 1 && !block.fresh) {
        if (typeof p.$o === "number" && p.$o >= 0) {
          const phase = p.$o % size;
          if (phase === 0) {
            if (block.svk === kind && block.sv !== undefined) return { $b: block.sv, $o: p.$o / size };
            if (block.svk2 === kind && block.sv2 !== undefined) return { $b: block.sv2, $o: p.$o / size };
          } else if (block.svk === kind && block.svp !== undefined) {
            const pv = block.svp[phase];
            if (pv !== undefined) return { $b: pv, $o: (p.$o - phase) / size };
          }
        }
        return globalThis.__rt._scalar_view(p, size, kind);
      }
      if (block === undefined) {
        if (globalThis.__rt._uninit_owner !== null && p.$o === 0) {
          const own = globalThis.__rt._uninit_owner.get(p.$b);
          if (own !== undefined && own.size === size) {
            let untouched = true;
            for (let i = 0; i < p.$b.length; i++) {
              if (p.$b[i] !== undefined) { untouched = false; break; }
            }
            if (untouched) return { $b: own.buf, $o: own.off };
          }
        }
        return globalThis.__rt._scalar_view(p, size, kind);
      }
      if (block.typed !== undefined && p.$b !== block.typed && block.hdr === undefined
          && block.sk !== undefined && ArrayBuffer.isView(block.typed)
          && block.raw instanceof Uint8Array && block.raw.buffer === block.typed.buffer) {
        if (block.es === size && block.sk === kind && p.$o % size === 0) {
          return { $b: block.typed, $o: p.$o / size };
        }
        return globalThis.__rt._scalar_view({ $b: block.raw, $o: p.$o }, size, kind);
      }
      if (globalThis.__rt._bv === null && block.es === size && !block.fresh && block.typed === undefined && p.$o === 0) {
        return p;
      }
      return globalThis.__rt._retype(p, block, size, mk, kind, undefined, globalThis.__rt._scalar_view);
    }
    if (globalThis.__rt._uninit_owner !== null && p.$o === 0) {
      const own = globalThis.__rt._uninit_owner.get(p.$b);
      if (own !== undefined && own.size === size) {
        let untouched = true;
        for (let i = 0; i < p.$b.length; i++) {
          if (p.$b[i] !== undefined) { untouched = false; break; }
        }
        if (untouched) return { $b: own.buf, $o: own.off };
      }
    }
    return globalThis.__rt._scalar_view(p, size, kind);
  }
  return globalThis.__rt.unscale(p, size, mk, undefined, tfp);
}

// Byte-pointer cast (`*const/mut u8|i8 -> *const/mut To`) where `To` is a single-scalar-field
// zero-padding indirect aggregate (e.g. `hashbrown::control::Group(u64)` under dev-mode
// `-Cdebug-assertions=on`, before release newtype erasure peels it). Fresh heap blocks,
// already-retyped non-1-byte blocks, and scaled byte views delegate straight to `unscale`
// (preserving allocation retyping and all fail-closed retype guards); non-fresh 1-byte storage
// (such as `hashbrown` control bytes or `&[u8]`) gets an aliasing `pod_unelem_view` over
// `_scalar_view` without enabling `_bv_enable` or touching `block.split`.
globalThis.__rt.unscale_pod_scalar = (p, elemSize, count, kind, dag, tfp) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      const sv = globalThis.__rt._scalar_view(
        { $b: globalThis.__rt._w2.live_bytes(), $o: w2Addr & 0x7fffffff },
        elemSize,
        kind,
      );
      return globalThis.__rt.pod_unelem_view(sv, count, dag);
    }
  }
  const size = elemSize * count;
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p, size);
  }
  if (p !== null && typeof p === "object") {
    const fb = globalThis.__rt._extract_field_back(p);
    if (fb !== undefined) return fb;
  }
  const root = dag.length - 1;
  const mk = () => globalThis.__rt._dag_init(dag, root);
  const cl = (v) => globalThis.__rt._dag_clone(dag, root, v);
  if (p !== null && typeof p === "object" && p.$s === undefined && typeof p.$b !== "number") {
    if (globalThis.__rt._uninit_owner !== null && p.$o === 0) {
      const own = globalThis.__rt._uninit_owner.get(p.$b);
      if (own !== undefined && own.size === size) {
        let untouched = true;
        for (let i = 0; i < p.$b.length; i++) {
          if (p.$b[i] !== undefined) { untouched = false; break; }
        }
        if (untouched) return { $b: own.buf, $o: own.off };
      }
    }
    if (globalThis.__rt._blocks !== null) {
      const rawBuf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(p.$b) : p.$b;
      const block = globalThis.__rt._heap_block(rawBuf);
      if (block === undefined || (block.es === 1 && !block.fresh)) {
        const sv = globalThis.__rt._scalar_view(p, elemSize, kind);
        return globalThis.__rt.pod_unelem_view(sv, count, dag);
      }
    } else {
      return globalThis.__rt.pod_unelem_view(globalThis.__rt._scalar_view(p, elemSize, kind), count, dag);
    }
  }
  return globalThis.__rt.unscale(p, size, mk, cl, tfp);
};

// thin(p, size, signed): the pointer `from_raw_parts` answers with when the
// metadata is `()`, which is to say no rebuild at all -- a thin pointer *is*
// its data pointer, over `size`-wide elements.
//
// All of the work is in the erasure that data pointer arrived through.
// `from_raw_parts` takes a `*const impl Thin`, and `with_metadata_of` -- how
// `byte_offset`, `byte_add` and `byte_sub` are written -- hands it
// `self as *const ()`. So the value can be the scaled byte slot that
// `cast::<u8>()` produced, which has to be keyed back into elements, or a plain
// slot that is already one, or the reference form of an aggregate, or an address.
// Only the record knows which, so it is asked rather than guessed from the type,
// the same way `unwindow` is.
globalThis.__rt.thin = (p, size, signed) => {
  if (p && typeof p === "object" && !p.$s && !p.$es && p.$fp === undefined) {
    const b = p.$b;
    if (
      b && typeof b === "object" &&
      typeof p.$o === "number" && p.$o >= 0 &&
      p.$f === undefined &&
      (p.$l === undefined || p.$o !== 0 || !("$b" in b))
    ) {
      if (globalThis.__rt._bv !== null && _has_views && b[globalThis.__rt._view_sym] !== undefined) {
        return _thin_slow(p, size, signed);
      }
      const block = globalThis.__rt._blk_get(b);
      if (!block || !block.typed || b === block.typed) return p;
    } else if (
      b === undefined && p.$p === undefined && p.length === undefined && !("$b" in p) &&
      (globalThis.__rt._offset0_of === null || globalThis.__rt._offset0_of.get(p) === undefined)
    ) {
      const boxed = globalThis.__rt.box(p);
      if (!boxed.$es && !boxed.$s) return size === 1 ? _thin_field1(boxed) : boxed;
    }
  }
  return _thin_slow(p, size, signed);
};
function _thin_slow(p, size, signed) {
  if (
    size === 1 && p !== null && typeof p === "object" &&
    p.$s === undefined && p.$es === undefined && p.$fp === undefined && p.$l === undefined &&
    p.$b !== null && typeof p.$b === "object" &&
    (p.$f === 1 || typeof p.$o === "string") &&
    (!_has_views || p.$b[globalThis.__rt._view_sym] === undefined)
  ) {
    const block = globalThis.__rt._blk_get(p.$b);
    if (!block || !block.typed || p.$b === block.typed) return _thin_field1(p);
  }
  if (p === undefined) {
    return globalThis.__rt._zst_addr;
  }
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p, size);
  }
  if (p === null || typeof p !== "object") return p;
  while (p !== null && typeof p === "object" && p.$l !== undefined && p.$o === 0 && p.$s === undefined && p.$b !== null && typeof p.$b === "object" && "$b" in p.$b) {
    p = p.$b;
  }
  const fb = globalThis.__rt._extract_field_back(p);
  if (fb !== undefined) return fb;
  if (typeof p.$b === "number" && p.$pr === undefined) {
    const step = p.$s !== undefined ? 1 : p.$es !== undefined ? p.$es : size;
    const addr = (p.$b + (typeof p.$o === "number" ? p.$o * step : 0)) >>> 0;
    if (globalThis.__rt._live_addrs !== null && addr >= 4096) {
      const resolved = globalThis.__rt.resolve_addr(addr, size);
      if (typeof resolved === "object" && resolved !== null) p = resolved;
      else return addr;
    } else return addr;
  }
  if (
    size === 1 && p.$b !== null && typeof p.$b === "object" &&
    typeof p.$o === "number" && p.$pr === undefined && p.$pv === undefined &&
    globalThis.__rt._pod_unbyte_of !== null
  ) {
    const ub = globalThis.__rt._pod_unbyte_of.get(p.$b);
    if (ub !== undefined && (p.$s !== undefined || (p.$es !== undefined && p.$es > 1))) {
      const slot = { $b: ub.buf, $o: ub.off + (p.$s !== undefined ? p.$o : p.$o * ub.size) };
      if (signed === true && globalThis.__rt._bv !== null && globalThis.__rt._bv.sign_slice !== undefined) {
        return globalThis.__rt._bv.sign_slice(slot);
      }
      return slot;
    }
  }
  // A byte view: key it back, which throws unless the offset lands on an element.
  // No zero factory: a byte view is never a fresh block, so no retype can happen
  // here and there is nothing to fill.
  if (globalThis.__rt._op !== null && p.$s !== undefined) return size === 1 ? p : globalThis.__rt.unscale(p, size, null);
  if (globalThis.__rt._bv !== null) {
    const hit = globalThis.__rt._bv.thin(p, size, signed === true, globalThis.__rt._unscale_refuse_view);
    if (hit !== undefined) return hit;
  }
  const isArr1 = signed === 2;
  const thinByteOf = (buf, off, es) => {
    if (es === 1) return { $b: buf, $o: off };
    if (globalThis.__rt._pod_unbyte_of !== null && buf !== null && typeof buf === "object") {
      const ub = globalThis.__rt._pod_unbyte_of.get(buf);
      if (ub !== undefined) {
        const slot = { $b: ub.buf, $o: ub.off + off * ub.size };
        if (signed === true && globalThis.__rt._bv !== null && globalThis.__rt._bv.sign_slice !== undefined) {
          return globalThis.__rt._bv.sign_slice(slot);
        }
        return slot;
      }
    }
    const kind = _ta_scalar_kind(buf);
    if (kind !== undefined && globalThis.__rt._bv !== null) {
      const hit = globalThis.__rt._bv.thin(
        { $b: buf, $o: off, $es: es, $sk: kind },
        1,
        signed === true,
        globalThis.__rt._unscale_refuse_view,
      );
      if (hit !== undefined) return hit;
    }
    return { $b: buf, $o: off * es, $s: es };
  };
  // Already a slot -- including the provenance-less record `_named` reports on,
  // which stays as it is so that the operation that cannot answer says so.
  if ("$b" in p) {
    if (p.$es !== undefined && p.$pr === undefined && p.$pv === undefined && p.$s === undefined) {
      if (size > 1 && p.$es === size) {
        return p.$w !== undefined ? { $b: p.$b, $o: p.$o, $w: p.$w } : { $b: p.$b, $o: p.$o };
      }
      if (size === 1 && p.$es > 1 && typeof p.$o === "number") {
        if (p.$w !== undefined && ArrayBuffer.isView(p.$b) && !(p.$b instanceof DataView)) {
          return thinByteOf(p.$b, p.$o, p.$b.BYTES_PER_ELEMENT);
        }
        if (p.$w === undefined) {
          return thinByteOf(p.$b, p.$o, p.$es);
        }
      }
      if (
        size > 0 && size < p.$es && p.$es % size === 0 &&
        p.$w === undefined && typeof p.$o === "number" &&
        Array.isArray(p.$b) && p.$b.length > 0
      ) {
        let curBuf = p.$b;
        let curOff = p.$o;
        let curEs = p.$es;
        while (curEs > size && Array.isArray(curBuf) && curBuf.length > 0) {
          const el = curBuf[0];
          const n = Array.isArray(el) || (ArrayBuffer.isView(el) && !(el instanceof DataView))
            ? el.length
            : 0;
          if (n <= 0 || curEs % n !== 0 || curEs / n < size) break;
          curBuf = globalThis.__rt._flatten_view(curBuf, n);
          curOff *= n;
          curEs /= n;
        }
        if (curEs === size) {
          return { $b: curBuf, $o: curOff };
        }
      }
    }
    if (globalThis.__rt._blocks !== null && p.$b !== undefined && p.$b !== null && p.$es === undefined) {
      const block = globalThis.__rt._blk_get(p.$b);
      if (block !== undefined && block.typed !== undefined && p.$b !== block.typed && block.hdr === undefined) {
        if (globalThis.__rt._rg !== null && (block.regions !== undefined || block.es !== size) && typeof p.$o === "number") {
          const regSlot = globalThis.__rt._region_get_or_create(block, p.$b, p.$o, size);
          if (regSlot !== undefined) return regSlot;
        }
        if (block.es !== size) {
          throw __rt.abort_error(new Error(
            "mires: this heap block already holds " + block.es +
              "-byte elements, so it cannot be read as " + size + "-byte ones",
          ));
        }
        if (p.$o % size !== 0) {
          return {
            $b: globalThis.__rt._unscale_refuse_view(
              block.typed,
              p.$o,
              size,
              block.es,
              false,
              "mires: byte offset " + p.$o + " is not a multiple of " + size + ", so it does not name an element",
            ),
            $o: 0,
          };
        }
        return { $b: block.typed, $o: p.$o / size };
      }
    }
    if (size === 1 && p.$b !== null && typeof p.$b === "object" && (typeof p.$o === "string" || p.$f === 1)) {
      return _thin_field1(p);
    }
    return p;
  }
  // A bare aggregate: check erased array element views (`_element_view_of`), TypedArrays,
  // erased bare arrays (`$ae`), and recorded offset-0 strict prefix chains (`_offset0_of`)
  // before boxing as a single aggregate slot.
  if (globalThis.__rt._element_view_of !== null) {
    const ev = globalThis.__rt._element_view_of.get(p);
    if (ev !== undefined && ev.es !== undefined && ev.es > 0) {
      if (size === ev.es && !(isArr1 && ev.n === 1)) return { $b: ev.buf, $o: ev.off };
      if (size === 1 && ev.es > 1) return thinByteOf(ev.buf, ev.off, ev.es);
      if (ev.n > 1 && size === ev.n * ev.es && !(ev.es === 1 && p instanceof Uint8Array)) {
        return { $b: ev.buf, $o: ev.off, $w: ev.n };
      }
    }
  }
  if (ArrayBuffer.isView(p) && !(p instanceof DataView)) {
    const es = p.BYTES_PER_ELEMENT;
    if (size === es) {
      if (isArr1) {
        if (p.length > 1) return { $b: p, $o: 0, $w: 1 };
      } else {
        return { $b: p, $o: 0 };
      }
    }
    if (size === 1 && es > 1) return thinByteOf(p, 0, es);
  }
  if (Array.isArray(p) && _erased_arr_es !== null) {
    const aes = _erased_arr_es.get(p);
    if (aes !== undefined && aes > 0) {
      if (size === aes) {
        const innerIsArr = p.length > 0 && (Array.isArray(p[0]) || ArrayBuffer.isView(p[0]));
        if (isArr1 && !innerIsArr) {
          if (p.length > 1) return { $b: p, $o: 0, $w: 1 };
        } else {
          return { $b: p, $o: 0 };
        }
      }
      if (size === 1 && aes > 1) return thinByteOf(p, 0, aes);
    }
  }
  if (globalThis.__rt._offset0_of !== null) {
    const chain = globalThis.__rt._offset0_of.get(p);
    if (chain !== undefined && size < chain[0]) {
      if (globalThis.__rt._unelem_elem_of !== null) {
        const ue = globalThis.__rt._unelem_elem_of.get(p);
        if (ue !== undefined && ue.count > 0 && chain[0] === size * ue.count) {
          return { $b: ue.buf, $o: ue.off };
        }
      }
      let cur = p;
      const outerSize = chain[0];
      for (let i = 1; i < chain.length; i += 2) {
        if (chain[i + 1] === size) {
          return { $b: cur, $o: chain[i], $pr: globalThis.__rt.box(p), $ps: outerSize };
        }
        cur = cur[chain[i]];
        if (cur === null || cur === undefined || typeof cur !== "object") break;
      }
    }
  }
  const boxed = globalThis.__rt.box(p);
  if (
    boxed !== p &&
    (boxed.$es !== undefined ||
      boxed.$s !== undefined ||
      boxed.$pr !== undefined ||
      boxed.$pv !== undefined ||
      boxed.$fp !== undefined ||
      (_has_views && boxed.$b && typeof boxed.$b === "object" && boxed.$b[globalThis.__rt._view_sym] !== undefined))
  ) {
    return _thin_slow(boxed, size, signed);
  }
  if (size === 1 && (typeof boxed.$o === "string" || boxed.$f === 1)) {
    return _thin_field1(boxed);
  }
  return boxed;
}
function _ta_scalar_kind(ta) {
  if (!ArrayBuffer.isView(ta) || ta instanceof DataView) return undefined;
  if (ta instanceof Uint32Array) return "u32";
  if (ta instanceof Int32Array) return "i32";
  if (ta instanceof Uint16Array) return "u16";
  if (ta instanceof Int16Array) return "i16";
  if (ta instanceof Float32Array) return "f32";
  if (ta instanceof Float64Array) return "f64";
  if (typeof BigUint64Array === "function" && ta instanceof BigUint64Array) return "u64";
  if (typeof BigInt64Array === "function" && ta instanceof BigInt64Array) return "i64";
  return undefined;
}

// unwindow(p): a pointer to `[E; N]`, as a pointer to its first element.
//
// The two forms a pointer to an array can have are told apart here, because
// only the record knows which one it is. A window slot -- what an
// Memoized flattened array views backing `[[T; N]]::as_flattened()` and
// `as_flattened_mut()`: maps flat index `i` onto `outer[Math.floor(i / n)][i % n]`
// for both reads and writes without copying.
globalThis.__rt._flatten_views = null;
globalThis.__rt._flatten_view_of = null;
globalThis.__rt._flatten_view = (outer, n) => {
  if (globalThis.__rt._flatten_views === null) globalThis.__rt._flatten_views = new WeakMap();
  if (globalThis.__rt._flatten_view_of === null) globalThis.__rt._flatten_view_of = new WeakMap();
  let byN = globalThis.__rt._flatten_views.get(outer);
  if (byN === undefined) {
    byN = new Map();
    globalThis.__rt._flatten_views.set(outer, byN);
  }
  let view = byN.get(n);
  if (view !== undefined) return view;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  view = new Proxy([], {
    get(_t, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === "length") return outer.length * n;
      if (typeof prop === "string") {
        const idx = Number(prop);
        if (idx >= 0 && Number.isInteger(idx) && String(idx) === prop) {
          const row = Math.floor(idx / n);
          const r = outer[row];
          return r === undefined ? undefined : r[idx - row * n];
        }
      }
      if (prop === "slice") {
        return (start = 0, end = outer.length * n) => {
          const total = outer.length * n;
          const s = start < 0 ? Math.max(total + start, 0) : Math.min(start, total);
          const e = end < 0 ? Math.max(total + end, 0) : Math.min(end, total);
          const out = [];
          for (let i = s; i < e; i++) {
            const row = Math.floor(i / n);
            const r = outer[row];
            out.push(r === undefined ? undefined : r[i - row * n]);
          }
          return out;
        };
      }
      if (prop === "copyWithin") {
        return (target, start, end = outer.length * n) => {
          const total = outer.length * n;
          let to = target < 0 ? Math.max(total + target, 0) : Math.min(target, total);
          let from = start < 0 ? Math.max(total + start, 0) : Math.min(start, total);
          const fin = end < 0 ? Math.max(total + end, 0) : Math.min(end, total);
          const count = Math.min(fin - from, total - to);
          if (count <= 0) return receiver;
          const dir = from < to && to < from + count ? -1 : 1;
          if (dir < 0) {
            from += count - 1;
            to += count - 1;
          }
          for (let c = 0; c < count; c++) {
            const sr = Math.floor(from / n);
            const tr = Math.floor(to / n);
            let dstRow = outer[tr];
            if (dstRow === undefined) {
              dstRow = new Array(n);
              outer[tr] = dstRow;
            }
            const srcRow = outer[sr];
            dstRow[to - tr * n] = srcRow === undefined ? undefined : srcRow[from - sr * n];
            from += dir;
            to += dir;
          }
          return receiver;
        };
      }
      if (prop === "fill") {
        return (value, start = 0, end = outer.length * n) => {
          const total = outer.length * n;
          const s = start < 0 ? Math.max(total + start, 0) : Math.min(start, total);
          const e = end < 0 ? Math.max(total + end, 0) : Math.min(end, total);
          for (let i = s; i < e; i++) {
            const row = Math.floor(i / n);
            let r = outer[row];
            if (r === undefined) {
              r = new Array(n);
              outer[row] = r;
            }
            r[i - row * n] = value;
          }
          return receiver;
        };
      }
      if (prop === Symbol.iterator) {
        return function* () {
          const total = outer.length * n;
          for (let i = 0; i < total; i++) {
            const row = Math.floor(i / n);
            const r = outer[row];
            yield r === undefined ? undefined : r[i - row * n];
          }
        };
      }
      return Reflect.get(_t, prop, receiver);
    },
    set(_t, prop, value, receiver) {
      if (typeof prop === "string") {
        const idx = Number(prop);
        if (idx >= 0 && Number.isInteger(idx) && String(idx) === prop) {
          const row = Math.floor(idx / n);
          let r = outer[row];
          if (r === undefined) {
            r = new Array(n);
            outer[row] = r;
          }
          r[idx - row * n] = value;
          return true;
        }
      }
      return Reflect.set(_t, prop, value, receiver);
    },
    has(_t, prop) {
      if (typeof prop === "string") {
        const idx = Number(prop);
        if (idx >= 0 && Number.isInteger(idx) && String(idx) === prop) {
          return idx < outer.length * n;
        }
      }
      return Reflect.has(_t, prop);
    },
  });
  byN.set(n, view);
  globalThis.__rt._flatten_view_of.set(view, { buf: outer, n });
  return view;
};

// `as *const [E; N]` cast produces -- already spans elements of the buffer, so
// dropping `w` is the whole of it. A plain slot holds the array as its one
// element, so the pointer has to step into it. Both come back naming the same
// first element, which is what the cast owes. When the slot points into a
// multi-element buffer of `[E; N]` arrays (`&[[T; N]]`, `Vec<[T; N]>`), step
// into a memoized flattened view so indices past `N` reach subsequent rows.
globalThis.__rt.unwindow = (p, width) => {
  if (typeof p === "number") {
    return p > 0 && p < 4096 ? globalThis.__rt._dangling(p) : p;
  }
  if (p === null || typeof p !== "object") {
    throw __rt.abort_error(new Error("mires: this pointer does not name an array"));
  }
  // A bare array is the *reference* form of `&[E; N]` being reinterpreted as a thin
  // pointer (`Arguments::new`'s `&[u8; N] -> NonNull<u8>` transmute): the pointer to
  // its first element is the array itself with index zero.
  if (Array.isArray(p) || ArrayBuffer.isView(p)) {
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(p);
      if (ev !== undefined) return { $b: ev.buf, $o: ev.off };
    }
    return { $b: p, $o: 0 };
  }
  if (globalThis.__rt._has_w && p.$w !== undefined) {
    return { $b: p.$b, $o: p.$o };
  }
  if (typeof p.$b === "number" && p.$pr === undefined) {
    const step = p.$s !== undefined ? 1 : p.$es !== undefined ? p.$es : 1;
    const addr = (p.$b + (typeof p.$o === "number" ? p.$o * step : 0)) >>> 0;
    return addr > 0 && addr < 4096 ? globalThis.__rt._dangling(addr) : addr;
  }
  const buf = p.$b;
  const off = p.$o;
  if (globalThis.__rt._op !== null && p.$s !== undefined) {
    if (
      width === 0 ||
      width === undefined ||
      off !== 0 ||
      (!Array.isArray(buf) && !ArrayBuffer.isView(buf)) ||
      (!Array.isArray(buf[0]) && !ArrayBuffer.isView(buf[0]))
    ) {
      return p;
    }
  }
  if (globalThis.__rt._chunk_view_of !== null && typeof off === "number" && buf !== null && typeof buf === "object") {
    const cv = globalThis.__rt._chunk_view_of.get(buf);
    if (cv !== undefined) {
      return { $b: cv.buf, $o: cv.off + off * cv.width };
    }
  }
  if (typeof off === "number" && (Array.isArray(buf) || ArrayBuffer.isView(buf))) {
    if (globalThis.__rt._boxed.has(buf)) {
      const held = buf[0];
      if (globalThis.__rt._element_view_of !== null && held !== null && typeof held === "object") {
        const ev = globalThis.__rt._element_view_of.get(held);
        if (ev !== undefined) return { $b: ev.buf, $o: ev.off + off * ev.n };
      }
      if (off === 0) return { $b: held, $o: 0 };
      const n = width !== undefined
        ? width
        : (held !== null && held !== undefined && typeof held === "object" && typeof held.length === "number"
            ? held.length
            : 0);
      return { $b: held, $o: off * n };
    }
    const held = buf[off];
    if (globalThis.__rt._element_view_of !== null && held !== null && typeof held === "object") {
      const ev = globalThis.__rt._element_view_of.get(held);
      if (ev !== undefined) return { $b: ev.buf, $o: ev.off };
    }
    if (off === 0 && buf.length === 1 && held !== undefined) {
      const blk = globalThis.__rt._blk_get(buf);
      if (
        (ArrayBuffer.isView(held) || width === undefined ||
          (Array.isArray(held) && held.length === width && (!_has_views || buf[globalThis.__rt._view_sym] === undefined))) &&
        blk === undefined
      ) {
        return { $b: held, $o: 0 };
      }
      if (
        blk !== undefined &&
        !blk.fresh &&
        blk.hdr === undefined &&
        blk.split === undefined &&
        blk.regions === undefined &&
        (!_has_views || buf[globalThis.__rt._view_sym] === undefined) &&
        held !== null &&
        typeof held === "object" &&
        (ArrayBuffer.isView(held) || Array.isArray(held)) &&
        (width === undefined || held.length === width) &&
        globalThis.__rt._blk_get(held) === undefined &&
        Object.isExtensible(held)
      ) {
        const n = width !== undefined ? width : held.length;
        if (n > 0) {
          if (globalThis.__rt._flatten_view_of === null) {
            globalThis.__rt._flatten_view_of = new WeakMap();
          }
          const existing = globalThis.__rt._flatten_view_of.get(held);
          if (existing !== undefined) {
            if (existing.buf === buf && existing.n === n) {
              return { $b: held, $o: 0 };
            }
          } else if (!_has_views || held[globalThis.__rt._view_sym] === undefined) {
            globalThis.__rt._flatten_view_of.set(held, { buf, n });
            _tag_view(held);
            return { $b: held, $o: 0 };
          }
        }
      }
    }
    const sample = held !== undefined ? held : buf[0];
    const n = width !== undefined
      ? width
      : (sample !== null && sample !== undefined && typeof sample === "object" && typeof sample.length === "number"
          ? sample.length
          : 0);
    if (n > 0) {
      return { $b: globalThis.__rt._flatten_view(buf, n), $o: off * n };
    }
    if (held === undefined && width === 0) return p;
    if (buf.length === 0) return { $b: buf, $o: 0 };
    return { $b: held, $o: 0 };
  }
  const held = typeof off === "string" && !Object.prototype.hasOwnProperty.call(buf, off) ? undefined : buf[off];
  if (held === undefined && Object.prototype.hasOwnProperty.call(buf, "$rc")) {
    return buf.$tp !== undefined ? { $b: buf.$tp, $o: 0 } : p;
  }
  if (held === undefined && (width === 0 || p.$bo !== undefined)) {
    return p;
  }
  if (held === undefined && width !== undefined && width > 0) {
    const fresh = new Array(width);
    globalThis.__rt._set_prop(buf, off, fresh);
    return { $b: fresh, $o: 0 };
  }
  if (globalThis.__rt._element_view_of !== null && held !== null && typeof held === "object") {
    const ev = globalThis.__rt._element_view_of.get(held);
    if (ev !== undefined) return { $b: ev.buf, $o: ev.off };
  }
  return p.$pr !== undefined ? { $b: held, $o: 0, $pr: p } : { $b: held, $o: 0 };
};

