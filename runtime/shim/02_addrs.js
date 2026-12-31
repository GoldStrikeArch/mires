// A synthetic address must preserve alignment and byte distances. Element
// offsets scale by the pointee size, while byte offsets already include it.
// A zero-sized value can share an address as long as it is aligned and non-null.
//
// Symbol-backed synthetic address map with a lazy WeakMap fallback for
// non-extensible/frozen keys. Storing the base directly on extensible arrays
// and objects avoids V8's EphemeronHashTable old-space retention during tight
// synchronous loops (where minor GC scavenges young keys without shrinking a
// WeakMap's backing table until a full Mark-Compact runs), while keeping
// `{ ...obj }` / `Object.assign({}, obj)` clones distinct via non-enumerable
// symbol properties on non-array objects.
globalThis.__rt._addrs = (() => {
  const _sym = Symbol("mires.addr");
  const _has = Object.prototype.hasOwnProperty;
  const _desc = { value: 0, writable: true, configurable: true };
  let _has_obj_addr = false;
  let _fb = null;
  return {
    get: (k) => {
      if (k == null || (typeof k !== "object" && typeof k !== "function")) return undefined;
      const v = k[_sym];
      if (v !== undefined) {
        if (!_has_obj_addr || Array.isArray(k) || ArrayBuffer.isView(k) || _has.call(k, _sym)) return v;
        return undefined;
      }
      return _fb !== null ? _fb.get(k) : undefined;
    },
    has: (k) => {
      if (k == null || (typeof k !== "object" && typeof k !== "function")) return false;
      const v = k[_sym];
      if (v !== undefined) {
        return !_has_obj_addr || Array.isArray(k) || ArrayBuffer.isView(k) || _has.call(k, _sym);
      }
      return _fb !== null && _fb.has(k);
    },
    set(k, v) {
      if (Array.isArray(k) || ArrayBuffer.isView(k)) {
        if (k[_sym] !== undefined) {
          k[_sym] = v;
          return this;
        }
        if (Object.isExtensible(k)) {
          k[_sym] = v;
          return this;
        }
      } else {
        if (_has.call(k, _sym)) {
          k[_sym] = v;
          return this;
        }
        if (Object.isExtensible(k)) {
          try {
            _desc.value = v;
            Object.defineProperty(k, _sym, _desc);
            _desc.value = 0;
            _has_obj_addr = true;
            return this;
          } catch (_) {
            _desc.value = 0;
          }
        }
      }
      if (_fb === null) _fb = new WeakMap();
      _fb.set(k, v);
      return this;
    },
    delete: (k) => {
      if (k == null || (typeof k !== "object" && typeof k !== "function")) return false;
      if (_has.call(k, _sym)) {
        const had = k[_sym] !== undefined;
        k[_sym] = undefined;
        return had;
      }
      return _fb !== null && _fb.delete(k);
    },
  };
})();
// Real bases start at 4096 (so `NonNull::dangling()` small alignments never collide)
// and align to power-of-two sizes in 16..=4096 (so low bits reflect element alignment,
// which `fmt::Arguments` tests via `bits & 1`). `_zst_addr` is 2^29 (max alignment)
// and skipped when minting real bases so ZST pointers stay aligned, non-null and unique.
globalThis.__rt._addrNext = 4096;
globalThis.__rt._zst_addr = 536870912;
globalThis.__rt._addr_res = { k: null, o: 0, e: 1 };

// Shared pointer-to-(key, byteOffset, mintSize) resolution without minting.
// When `mask !== undefined` (power-of-two alignment mask in {1, 3, 7, 15}),
// returns `(addr(p, size) & mask)` directly without touching `_addrs` or
// `_addr_mint`: every synthetic base minted by `_addr_mint` is aligned to at
// least 16 (`k >= 4`), and `_zst_addr` (`2^29`) is also a multiple of 16, so
// the low `<= 4` bits depend only on the unwrapped byte offset (or bare/dangling
// integer address). When `mask === undefined`, returns a numeric address
// directly for bare/null/ZST/dangling pointers, or populates `_addr_res` and
// returns `null` for `addr()` to look up or mint.
globalThis.__rt._addr_resolve = (p, size, mask) => {
  if (
    typeof p === "object" && p !== null &&
    p.$b !== undefined && p.$pr === undefined && p.$f === undefined &&
    p.$bo === undefined && p.$ps === undefined &&
    typeof p.$o === "number"
  ) {
    let buf = p.$b;
    if (typeof buf === "object" && buf !== null && (!_has_views || buf[globalThis.__rt._view_sym] === undefined)) {
      const off = p.$o;
      let step, byteOff;
      const blk = globalThis.__rt._blocks !== null ? globalThis.__rt._blk_get(buf) : undefined;
      if (globalThis.__rt._blocks !== null && blk !== undefined && blk.typed !== undefined && buf !== blk.typed && blk.hdr === undefined) {
        buf = blk.typed;
        step = blk.es;
        byteOff = off;
      } else if (p.$s !== undefined) {
        step = p.$s;
        byteOff = off;
      } else {
        step = p.$es !== undefined ? p.$es : (p.$w !== undefined && p.$w > 0 ? size / p.$w : size);
        byteOff = off * step;
      }
      let ok = true;
      if (_has_boxed && Array.isArray(buf) && buf.length === 1 && globalThis.__rt._boxed.has(buf)) {
        const held = buf[0];
        if (held !== null && typeof held === "object") {
          if (_has_views && held[globalThis.__rt._view_sym] !== undefined) ok = false;
          else buf = held;
        }
      }
      if (ok && globalThis.__rt._nv_alias_of !== null) {
        let next;
        while ((next = globalThis.__rt._nv_alias_of.get(buf)) !== undefined) buf = next;
      }
      if (ok && (globalThis.__rt._boxes === null || globalThis.__rt._boxes.get(buf) === undefined)) {
        if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && buf[globalThis.__rt._w2.bufSym] === 1) {
          const res = (2147483648 + byteOff) >>> 0;
          return mask !== undefined ? (res & mask) : res;
        }
        const align = _has_dangling && Array.isArray(buf) && buf.length === 0 ? globalThis.__rt._dangling_of.get(buf) : undefined;
        if (align !== undefined) {
          const res = (align + byteOff) >>> 0;
          return mask !== undefined ? (res & mask) : res;
        }
        if (mask !== undefined) return byteOff & mask;
        const r = globalThis.__rt._addr_res;
        r.k = buf;
        r.o = byteOff;
        r.e = step;
        return null;
      }
    }
  }
  let outerPs;
  while (typeof p === "object" && p !== null && p.$pr !== undefined) {
    if (p.$ps !== undefined) {
      size = p.$ps;
      outerPs = p.$ps;
    }
    p = p.$pr;
  }
  if (typeof p === "number") return mask !== undefined ? (p & mask) : (p >>> 0);
  if (p === null) return 0;
  if (p === undefined) return mask !== undefined ? 0 : globalThis.__rt._zst_addr;
  if (typeof p === "object" && !("$b" in p)) {
    if (_has_dangling && p.length === 0) {
      const da = globalThis.__rt._dangling_of.get(p);
      if (da !== undefined) return mask !== undefined ? (da & mask) : (da >>> 0);
    }
    if (globalThis.__rt._field_view_of !== null && globalThis.__rt._field_view_of.has(p)) {
      return globalThis.__rt._addr_resolve({ $b: p, $o: 0 }, size, mask);
    }
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(p);
      if (ev !== undefined) {
        const elemSize = ev.es !== undefined ? ev.es : (ev.n > 0 ? size / ev.n : size);
        return globalThis.__rt._addr_resolve({ $b: ev.buf, $o: ev.off }, elemSize, mask);
      }
    }
    if (globalThis.__rt._boxes !== null) {
      const slot = globalThis.__rt._boxes.get(p);
      if (slot !== undefined && slot.$b[slot.$o] === p) {
        const block = globalThis.__rt._blk_get(slot.$b);
        return globalThis.__rt._addr_resolve(slot, block !== undefined ? block.es : size, mask);
      }
    }
  }
  globalThis.__rt._named(p, "addr");
  let buf = p.$b;
  const hasBo = p.$bo !== undefined;
  let off = hasBo ? p.$bo : (typeof p.$o === "number" ? p.$o : 0);
  let fieldKey = hasBo || typeof p.$o !== "number" ? p.$o : undefined;
  let inBytes = hasBo || p.$s !== undefined;
  let flatMul = 1;
  let fDeref = !hasBo && p.$f !== undefined && p.$s === undefined && p.$w === undefined;
  let fKey = p.$o;
  let fOff;
  let parentSize = p.$ps;
  let es = p.$s !== undefined ? p.$s : (p.$es !== undefined ? p.$es : outerPs);
  let w = p.$w;
  let evEs;
  while (typeof buf === "object" && buf !== null) {
      if (globalThis.__rt._chunk_view_of !== null) {
        const cv = globalThis.__rt._chunk_view_of.get(buf);
        if (cv !== undefined) {
          if (inBytes) {
            const elemEs = cv.es !== undefined ? cv.es : (es !== undefined && cv.width > 0 ? es / cv.width : undefined);
            off = elemEs !== undefined ? off + cv.off * elemEs : off + cv.off;
          } else {
            off = cv.off + off * cv.width;
            if (es !== undefined && cv.width > 0) es = es / cv.width;
            else if (cv.es !== undefined) es = cv.es;
            w = cv.width;
          }
          buf = cv.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_elem_view_of !== null) {
        const pev = globalThis.__rt._pod_elem_view_of.get(buf);
        if (pev !== undefined) {
          if (pev.bo !== undefined) {
            off = (inBytes ? off : off * (es !== undefined ? es : size)) + pev.bo;
            inBytes = true;
            fieldKey = pev.key;
            if (pev.ps !== undefined && (parentSize === undefined || pev.ps > parentSize)) {
              parentSize = pev.ps;
            }
          } else if (pev.key !== undefined) {
            fieldKey = pev.key;
            off = 0;
          } else {
            flatMul *= pev.count;
          }
          buf = pev.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_unelem_of !== null) {
        const pub = globalThis.__rt._pod_unelem_of.get(buf);
        if (pub !== undefined) {
          if (!inBytes) {
            off = pub.off + off * pub.count;
            if (es !== undefined && pub.count > 0) es = es / pub.count;
            w = pub.count;
          } else {
            const elemEs = es !== undefined && pub.count > 0 ? es / pub.count : undefined;
            off = elemEs !== undefined ? off + pub.off * elemEs : off + pub.off;
          }
          buf = pub.buf;
          continue;
        }
      }
      if (globalThis.__rt._flatten_view_of !== null) {
        const fv = globalThis.__rt._flatten_view_of.get(buf);
        if (fv !== undefined) {
          flatMul *= fv.n;
          buf = fv.buf;
          continue;
        }
      }
      if (globalThis.__rt._element_view_of !== null) {
        const ev = globalThis.__rt._element_view_of.get(buf);
        if (ev !== undefined) {
          const elemEs = ev.es !== undefined ? ev.es : es;
          off = inBytes && elemEs !== undefined ? off + ev.off * elemEs : off + ev.off;
          if (ev.es !== undefined) evEs = ev.es;
          buf = ev.buf;
          continue;
        }
        if (fieldKey === undefined && _has_boxed && globalThis.__rt._boxed.has(buf)) {
          const held = buf[0];
          const bev = held !== null && typeof held === "object"
            ? globalThis.__rt._element_view_of.get(held)
            : undefined;
          if (bev !== undefined) {
            const elemEs = bev.es !== undefined
              ? bev.es
              : (es !== undefined && bev.n > 0 ? es / bev.n : es);
            off = inBytes && elemEs !== undefined ? off + bev.off * elemEs : bev.off + off * bev.n;
            if (elemEs !== undefined) {
              evEs = elemEs;
              if (!inBytes) es = elemEs;
            }
            w = bev.n;
            buf = bev.buf;
            continue;
          }
        }
      }
      if (globalThis.__rt._field_view_of !== null) {
        const fvo = globalThis.__rt._field_view_of.get(buf);
        if (fvo !== undefined) {
          if (fvo.ps !== undefined && (parentSize === undefined || fvo.ps > parentSize)) {
            parentSize = fvo.ps;
          }
          if (fvo.bo !== undefined) {
            off = (inBytes ? off : off * (es !== undefined ? es : size)) + fvo.bo;
            inBytes = true;
            buf = fvo.obj;
            fieldKey = fvo.key;
            fDeref = false;
            continue;
          }
          if (fvo.f) {
            fDeref = true;
            fKey = fvo.key;
            fOff = inBytes ? off : off * (es !== undefined ? es : size);
            off = 0;
            inBytes = true;
            buf = fvo.obj;
            fieldKey = fvo.key;
            continue;
          }
          if (inBytes || off === 0) {
            buf = fvo.obj;
            fieldKey = fvo.key;
            continue;
          }
        }
      }
      if (globalThis.__rt._pod_view_of !== null) {
        const pv = globalThis.__rt._pod_view_of.get(buf);
        if (pv !== undefined) {
          buf = pv.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_unbyte_of !== null) {
        const ub = globalThis.__rt._pod_unbyte_of.get(buf);
        if (ub !== undefined) {
          off = ub.off + (inBytes ? off : off * ub.size);
          inBytes = true;
          es = 1;
          buf = ub.buf;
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
      if (globalThis.__rt._scalar_view_of !== null) {
        const scalar = globalThis.__rt._scalar_view_of.get(buf);
        if (scalar !== undefined) {
          off = (inBytes ? off : off * scalar.size) + scalar.phase;
          inBytes = true;
          es = 1;
          buf = scalar.buf;
          continue;
        }
      }
      if (globalThis.__rt._bv !== null) {
        const bv = globalThis.__rt._bv.get_bv(buf);
        if (bv !== undefined) {
          if (bv.pr !== undefined) {
            const prRes = globalThis.__rt._addr_resolve(bv.pr, bv.ps, mask);
            if (prRes !== null) {
              const total = (prRes + off) >>> 0;
              return mask !== undefined ? (total & mask) : total;
            }
            globalThis.__rt._addr_res.o += off;
            return null;
          }
          if (bv.bo !== undefined) off += bv.bo;
          if (bv.ps !== undefined && (parentSize === undefined || bv.ps > parentSize)) parentSize = bv.ps;
          inBytes = true;
          es = bv.size;
          if (bv.key !== undefined) fieldKey = bv.key;
          buf = bv.buf;
          continue;
        }
        if (globalThis.__rt._bv.get_pref !== undefined) {
          const pref = globalThis.__rt._bv.get_pref(buf);
          if (pref !== undefined) {
            inBytes = true;
            es = pref.ps;
            buf = pref.buf;
            continue;
          }
        }
      }
      if (globalThis.__rt._unscale_refuse_of !== null) {
        const ur = globalThis.__rt._unscale_refuse_of.get(buf);
        if (ur !== undefined) {
          off = ur.off + (inBytes ? off : off * ur.size);
          inBytes = true;
          es = ur.origScale !== undefined && !ur.isBv ? ur.origScale : 1;
          buf = ur.buf;
          continue;
        }
      }
      if (globalThis.__rt._split_of !== null) {
        const sp = globalThis.__rt._split_of.get(buf);
        if (sp !== undefined) {
          off = sp.pad + (inBytes ? off : off * sp.es);
          inBytes = true;
          es = 1;
          buf = sp.raw;
          continue;
        }
      }
      if (globalThis.__rt._region_of !== null) {
        const reg = globalThis.__rt._region_of.get(buf);
        if (reg !== undefined) {
          off = reg.byteBase + (inBytes ? off : off * reg.es);
          inBytes = true;
          es = 1;
          buf = reg.addrBuf;
          continue;
        }
      }
      if (globalThis.__rt._blocks !== null) {
        const blk = globalThis.__rt._blk_get(buf);
        if (blk !== undefined && blk.typed !== undefined && buf !== blk.typed && blk.hdr === undefined) {
          inBytes = true;
          es = blk.es;
          buf = blk.typed;
          continue;
        }
      }
      break;
    }
  const step = es !== undefined
    ? es
    : evEs !== undefined
    ? evEs
    : (w !== undefined && w > 0 ? size / w : size);
  if (typeof buf === "number") {
    const res = (buf + (inBytes ? off : off * step)) >>> 0;
    return mask !== undefined ? (res & mask) : res;
  }
  let key = typeof buf === "object" && buf !== null ? buf : p;
  if (fDeref && typeof key === "object" && key !== null) {
    const held = Object.prototype.hasOwnProperty.call(key, fKey) ? key[fKey] : undefined;
    if (held !== null && typeof held === "object") {
      key = held;
      fieldKey = undefined;
      off = fOff !== undefined ? fOff : 0;
    }
  }
  if (fieldKey === undefined && _has_boxed && typeof key === "object" && key !== null && globalThis.__rt._boxed.has(key)) {
    const held = key[0];
    if (held !== null && typeof held === "object") key = held;
  }
  if (typeof key === "object" && key !== null && globalThis.__rt._nv_alias_of !== null) {
    let next;
    while ((next = globalThis.__rt._nv_alias_of.get(key)) !== undefined) key = next;
  }
  const byteOff = inBytes ? off : off * step;
  if (typeof key === "object" && key !== null && globalThis.__rt._boxes !== null) {
    const slot = globalThis.__rt._boxes.peek(key);
    if (
      slot !== undefined &&
      slot.$b !== undefined &&
      slot.$b !== key &&
      (slot.$b[slot.$o] === key ||
        (slot.$o === "$v" &&
          slot.$b.$v === undefined &&
          Object.prototype.hasOwnProperty.call(slot.$b, "$rc"))) &&
      !(_has_boxed && globalThis.__rt._boxed.has(slot.$b))
    ) {
      const block = globalThis.__rt._blk_get(slot.$b);
      const parentStep = block !== undefined
        ? block.es
        : (slot.$es !== undefined ? slot.$es : (parentSize !== undefined ? parentSize : size));
      const parentRes = globalThis.__rt._addr_resolve(slot, parentStep, mask);
      if (parentRes !== null) {
        const total = (parentRes + byteOff) >>> 0;
        return mask !== undefined ? (total & mask) : total;
      }
      const r = globalThis.__rt._addr_res;
      r.o += byteOff;
      return null;
    }
  }
  if (
    globalThis.__rt._w2 !== null &&
    globalThis.__rt._w2.active &&
    typeof key === "object" && key !== null &&
    key[globalThis.__rt._w2.bufSym] === 1
  ) {
    const res = (2147483648 + byteOff) >>> 0;
    return mask !== undefined ? (res & mask) : res;
  }
  const align = _has_dangling && key.length === 0 ? globalThis.__rt._dangling_of.get(key) : undefined;
  if (align !== undefined) {
    const res = (align + byteOff) >>> 0;
    return mask !== undefined ? (res & mask) : res;
  }
  if (mask !== undefined) return byteOff & mask;
  const r = globalThis.__rt._addr_res;
  r.k = key;
  r.o = byteOff;
  let mintEs = step * flatMul;
  if (parentSize !== undefined && parentSize > mintEs) mintEs = parentSize;
  if (fieldKey !== undefined && byteOff + step > mintEs) mintEs = byteOff + step;
  r.e = mintEs;
  return null;
};

// ptr_align_mask(p, size, mask): exact `(addr(p, size) & mask)` for power-of-two
// alignment masks `mask` in {1, 3, 7, 15} (align <= 16), without minting a
// synthetic address or touching `_addrs`/`_live_addrs`/`FinalizationRegistry`.
globalThis.__rt.ptr_align_mask = (p, size, mask) => {
  if (typeof p === "number") return p & mask;
  if (typeof p === "object" && p !== null) {
    if (
      p.$pr === undefined && p.$f === undefined &&
      p.$bo === undefined && p.$ps === undefined &&
      p.$s === undefined && p.$es === undefined && p.$w === undefined
    ) {
      const buf = p.$b, off = p.$o;
      if (
        typeof off === "number" &&
        typeof buf === "object" && buf !== null &&
        (!_has_views || buf[globalThis.__rt._view_sym] === undefined) &&
        (globalThis.__rt._boxes === null || globalThis.__rt._boxes.get(buf) === undefined) &&
        (!Array.isArray(buf) ||
          (!(_has_dangling && buf.length === 0) &&
            !(_has_boxed && buf.length === 1 && globalThis.__rt._boxed.has(buf))))
      ) {
        const blk = globalThis.__rt._blk_get(buf);
        if (blk === undefined || blk.typed === undefined || buf === blk.typed || blk.hdr !== undefined) {
          return (off * size) & mask;
        }
      } else if (
        buf === undefined && off === undefined &&
        (!_has_views || p[globalThis.__rt._view_sym] === undefined) &&
        (globalThis.__rt._element_view_of === null || !globalThis.__rt._element_view_of.has(p)) &&
        (!_has_dangling || !Array.isArray(p) || p.length !== 0) &&
        globalThis.__rt._boxes !== null
      ) {
        // Live bare JS object (e.g. `ArcInner` in `Weak::is_dangling`): resolve its single
        // enclosing slot directly instead of recursing through `_addr_resolve`.
        const slot = globalThis.__rt._boxes.get(p);
        if (
          slot !== undefined &&
          slot.$pr === undefined && slot.$f === undefined &&
          slot.$bo === undefined && slot.$ps === undefined &&
          slot.$s === undefined && slot.$es === undefined && slot.$w === undefined &&
          typeof slot.$o === "number" &&
          typeof slot.$b === "object" && slot.$b !== null &&
          (!_has_views || slot.$b[globalThis.__rt._view_sym] === undefined) &&
          (!_has_dangling || !Array.isArray(slot.$b) || slot.$b.length !== 0)
        ) {
          const sbuf = slot.$b;
          const isBoxed = _has_boxed && Array.isArray(sbuf) && sbuf.length === 1 && globalThis.__rt._boxed.has(sbuf);
          if (isBoxed && slot.$o === 0) {
            return 0;
          }
          if (!isBoxed && globalThis.__rt._boxes.get(sbuf) === undefined) {
            const blk = globalThis.__rt._blk_get(sbuf);
            if (blk === undefined || blk.typed === undefined || sbuf === blk.typed || blk.hdr !== undefined) {
              const step = blk !== undefined ? blk.es : size;
              return (slot.$o * step) & mask;
            }
          }
        }
      }
    }
  }
  return globalThis.__rt._addr_resolve(p, size, mask);
};

globalThis.__rt.addr = (p, size, expose) => {
  if (typeof p === "number") return p >>> 0;
  let key, byteOff, mintEs;
  if (
    typeof p === "object" && p !== null &&
    p.$pr === undefined && p.$f === undefined &&
    p.$bo === undefined && p.$ps === undefined &&
    p.$s === undefined && p.$es === undefined && p.$w === undefined
  ) {
    const buf = p.$b, off = p.$o;
    if (
      typeof off === "number" &&
      typeof buf === "object" && buf !== null &&
      (!_has_views || buf[globalThis.__rt._view_sym] === undefined)
    ) {
      const blk = globalThis.__rt._blk_get(buf);
      if (blk === undefined || blk.typed === undefined || buf === blk.typed || blk.hdr !== undefined) {
        let k = buf;
        if (Array.isArray(buf)) {
          if (_has_boxed && buf.length === 1 && globalThis.__rt._boxed.has(buf)) {
            const held = buf[0];
            if (held !== null && typeof held === "object") {
              if ((_has_views && held[globalThis.__rt._view_sym] !== undefined) || (_has_dangling && Array.isArray(held) && held.length === 0)) {
                k = undefined;
              } else {
                k = held;
              }
            }
          } else if (_has_dangling && buf.length === 0) {
            k = undefined;
          }
        }
        if (k !== undefined && globalThis.__rt._nv_alias_of !== null) {
          let next;
          while ((next = globalThis.__rt._nv_alias_of.get(k)) !== undefined) k = next;
        }
        if (k !== undefined && (globalThis.__rt._boxes === null || globalThis.__rt._boxes.get(k) === undefined)) {
          if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && k[globalThis.__rt._w2.bufSym] === 1) {
            return (2147483648 + off * size) >>> 0;
          }
          key = k;
          byteOff = off * size;
          mintEs = size;
        }
      }
    }
  }
  if (key === undefined) {
    const direct = globalThis.__rt._addr_resolve(p, size, undefined);
    if (direct !== null) return direct;
    const r = globalThis.__rt._addr_res;
    key = r.k;
    byteOff = r.o;
    mintEs = r.e;
    r.k = null;
  }
  let base = globalThis.__rt._addrs.get(key);
  if (base === undefined) {
    base = globalThis.__rt._addr_mint(key, mintEs, expose);
  } else if (expose !== 0 && _addr_unexposed !== null && _addr_unexposed.has(key)) {
    _addr_unexposed.delete(key);
    if (key[globalThis.__rt._freed] !== true) {
      globalThis.__rt._addr_mint(key, mintEs, expose, base);
    }
  }
  return (base + byteOff) >>> 0;
};

// addr_diff(a, b, es): exact `((addr(a, step) >>> 0) - (addr(b, step) >>> 0)) >>> 0` without
// minting synthetic addresses when both pointers name the same plain buffer.
globalThis.__rt.addr_diff = (a, b, es) => {
  const step = es === undefined ? 1 : es;
  if (a === b) {
    if (a === null || typeof a === "number" || (typeof a === "object" && (a.$b !== undefined || !("$b" in a)))) {
      return 0;
    }
  }
  if (
    a !== null && b !== null && typeof a === "object" && typeof b === "object" &&
    a.$b === b.$b && a.$s === b.$s && a.$es === b.$es &&
    a.$w === undefined && b.$w === undefined &&
    a.$f === undefined && b.$f === undefined &&
    a.$bo === undefined && b.$bo === undefined &&
    a.$pr === undefined && b.$pr === undefined &&
    a.$pv === undefined && b.$pv === undefined
  ) {
    const buf = a.$b, ao = a.$o, bo = b.$o;
    if (
      typeof buf === "object" && buf !== null &&
      typeof ao === "number" && typeof bo === "number" &&
      (ao | 0) === ao && (bo | 0) === bo &&
      (!_has_views || buf[globalThis.__rt._view_sym] === undefined) &&
      (buf instanceof Uint8Array ||
        (ArrayBuffer.isView(buf) && !(buf instanceof DataView)) ||
        (Array.isArray(buf) && !(_has_boxed && buf.length === 1 && globalThis.__rt._boxed.has(buf))))
    ) {
      if (a.$s !== undefined || a.$es === 1 || (a.$es === undefined && step === 1)) {
        return (ao - bo) >>> 0;
      }
      const eff = a.$es !== undefined ? a.$es : step;
      if (typeof eff === "number" && (eff | 0) === eff && eff > 1 && eff <= 0x100000) {
        const blk = globalThis.__rt._blk_get(buf);
        if (blk === undefined || blk.typed === undefined || buf === blk.typed || blk.hdr !== undefined) {
          return Math.imul(ao - bo, eff) >>> 0;
        }
      }
    }
  }
  return (((globalThis.__rt.addr(a, step, 0) >>> 0) - (globalThis.__rt.addr(b, step, 0) >>> 0)) >>> 0);
};

// The synthetic address space. A usize is 32 bits, so every base has to fit in
// 2^32 -- and a base that was never given back would exhaust it: one per
// `NonNull::new` on a fresh allocation is a million allocations, which a
// long-running page reaches. So bases are carved like a buddy allocator.
//
// A buffer of `n` bytes takes a granule of `2^k` bytes, the smallest power of
// two that holds it, at least 16 and at most 4096, and its base is a multiple of
// the granule: every type's alignment divides its size, so a buffer is aligned
// for anything it can hold (a buffer larger than 4096 bytes is aligned to 4096,
// as before). Granules come from a per-size free list first and from a bump
// pointer otherwise; the alignment gap the bump leaves is split into smaller
// free granules rather than lost. A base is handed back:
//
//   * by `dealloc`, for a heap block (`_addr_release`). The freed buffer keeps
//     its entry, so a dangling pointer still answers the address it had, and a
//     later allocation may reuse it -- exactly as a native allocator does;
//   * by a FinalizationRegistry, for any other buffer (a stack array, a box, a
//     string's byte view) once the engine has collected it, which is the moment
//     nothing can ask for that address again.
//
// A base is therefore unique among the buffers that are alive, and stable for a
// buffer's whole lifetime. Only when the bump pointer reaches 2^32 with no free
// granule of the size asked is there no base to give, and that is a refusal that
// says so rather than an address that wraps to null.
globalThis.__rt._live_addrs = null;
globalThis.__rt._fn_addrs = null;
globalThis.__rt._need_live_addrs = false;
let _has_resolve_addr = false;
let _has_resolve_fn_addr = false;

// resolve_fn_addr(addr): O(1) reverse lookup for minted JS function addresses only.
// Used by indirect calls (`RCallee::Indirect`) so indirect function calls never retain
// `resolve_addr`, `_live_addrs`, `_opaque_copy`, `_boxes`, or `WeakRef`/`FinalizationRegistry`
// tracking on exposed data objects.
globalThis.__rt.resolve_fn_addr = (() => {
  _has_resolve_fn_addr = true;
  return (addr) => {
    if (typeof addr !== "number" || globalThis.__rt._fn_addrs === null || addr < 4096 || (addr >>> 0) !== addr) {
      return addr;
    }
    const entry = globalThis.__rt._fn_addrs.get(addr);
    if (entry === undefined) return addr;
    const fn = entry.ref !== undefined ? entry.ref.deref() : entry.fn;
    if (fn === undefined) {
      globalThis.__rt._fn_addrs.delete(addr);
      return addr;
    }
    return fn;
  };
})();

function _resolve_nested_arr(buf, es, byteOff, elemSize) {
  let cur = buf;
  let curEs = es;
  let off = byteOff;
  while (
    elemSize > 0 &&
    curEs > elemSize &&
    curEs % elemSize === 0 &&
    Array.isArray(cur) &&
    cur.length > 0
  ) {
    const idx = Math.floor(off / curEs);
    const rem = off - idx * curEs;
    if (idx === cur.length && rem === 0) {
      const last = cur[cur.length - 1];
      if ((Array.isArray(last) || ArrayBuffer.isView(last)) && last.length > 0 && curEs % last.length === 0) {
        const subEs = curEs / last.length;
        if (subEs === elemSize) return { $b: last, $o: last.length };
        if (subEs > elemSize && subEs % elemSize === 0) {
          cur = last;
          curEs = subEs;
          off = curEs * last.length;
          continue;
        }
      }
      return undefined;
    }
    if (idx < 0 || idx >= cur.length) return undefined;
    const inner = cur[idx];
    if ((!Array.isArray(inner) && !ArrayBuffer.isView(inner)) || inner.length === 0 || curEs % inner.length !== 0) {
      return undefined;
    }
    const subEs = curEs / inner.length;
    if (subEs === elemSize) {
      return rem % elemSize === 0 ? { $b: inner, $o: rem / elemSize } : undefined;
    }
    if (subEs < elemSize || subEs % elemSize !== 0) return undefined;
    cur = inner;
    curEs = subEs;
    off = rem;
  }
  return undefined;
}

// resolve_addr(addr, elemSize): lazy reverse lookup from a live minted synthetic address back to
// its owning buffer slot. Stays O(1) when `_live_addrs === null` (zero cost when no addresses
// have been minted, or when `resolve_addr` is tree-shaken out of a program's minimal shim) and
// never resolves freed heap blocks or collected buffers.
globalThis.__rt.resolve_addr = (() => {
  globalThis.__rt._need_live_addrs = true;
  _has_resolve_addr = true;
  return (addr, elemSize) => {
    if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && typeof addr === "number" && (addr | 0) < 0) {
      return addr >>> 0;
    }
    if (typeof addr !== "number" || globalThis.__rt._live_addrs === null || addr < 4096 || (addr >>> 0) !== addr) {
      return addr;
    }
    const live = globalThis.__rt._live_addrs;
    const byBase = live.byBase;
    if (byBase.size === 0 && live.large.size === 0) return addr;
    let entry = byBase.get(addr);
    if (entry === undefined) {
      for (let sz = 16; sz <= 4096; sz *= 2) {
        const cand = byBase.get(addr - (addr & (sz - 1)));
        if (cand !== undefined && addr < cand.end) {
          entry = cand;
          break;
        }
      }
      if (entry === undefined && live.large.size > 0) {
        for (const cand of live.large.values()) {
          if (addr >= cand.base && addr < cand.end) {
            entry = cand;
            break;
          }
        }
      }
      if (entry === undefined && addr > 4096) {
        const prev = addr - 1;
        for (let sz = 16; sz <= 4096; sz *= 2) {
          const cand = byBase.get(prev - (prev & (sz - 1)));
          if (cand !== undefined && addr === cand.end) {
            entry = cand;
            break;
          }
        }
        if (entry === undefined && live.large.size > 0) {
          for (const cand of live.large.values()) {
            if (addr === cand.end) {
              entry = cand;
              break;
            }
          }
        }
      }
    }
    if (entry === undefined) return addr;
    const byteOff = addr - entry.base;
    if (entry.block !== undefined) {
      const blk = entry.block;
      const active = blk.typed !== undefined ? blk.typed : entry.buf;
      if (active[globalThis.__rt._freed] === true || globalThis.__rt._blk_get(active) !== blk) {
        byBase.delete(entry.base);
        if (entry.span > 4096) live.large.delete(entry.base);
        return addr;
      }
      const es = blk.es;
      if (elemSize === undefined) {
        if (byteOff % es === 0) return { $b: active, $o: byteOff / es };
        if (blk.raw !== undefined) return { $b: blk.raw, $o: byteOff };
        return { $b: active, $o: byteOff, $s: es };
      }
      if (elemSize === es) {
        if (byteOff % es === 0) return { $b: active, $o: byteOff / es };
        return addr;
      }
      if (elemSize < es) {
        const nested = _resolve_nested_arr(active, es, byteOff, elemSize);
        if (nested !== undefined) return nested;
      }
      if (es === 1 && blk.fresh && byteOff === 0) {
        return { $b: active, $o: 0 };
      }
      if (elemSize === 1 && es > 1) {
        if (blk.raw !== undefined) return { $b: blk.raw, $o: byteOff };
        return { $b: active, $o: byteOff, $s: es };
      }
      return addr;
    }
    const buf = entry.ref !== undefined ? entry.ref.deref() : entry.buf;
    if (buf === undefined) {
      byBase.delete(entry.base);
      if (entry.span > 4096) live.large.delete(entry.base);
      if (entry.unreg !== undefined) {
        const u = entry.unreg;
        entry.unreg = undefined;
        if (u >= 0) globalThis.__rt._addrFree[u].push(entry.base);
        else _addr_free_large(entry.base, -u);
      }
      return addr;
    }
    const es = entry.es;
    if (typeof buf === "function") {
      return byteOff === 0 && (elemSize === undefined || elemSize === 1) ? buf : addr;
    }
    if (entry.isObj) {
      if (byteOff === 0 && (elemSize === undefined || elemSize === es)) {
        if (globalThis.__rt._boxes !== null) {
          const slot = globalThis.__rt._boxes.get(buf);
          if (slot !== undefined && slot.$b[slot.$o] === buf) return slot;
        }
        return { $b: [buf], $o: 0 };
      }
      if (elemSize === 1) {
        if (globalThis.__rt._boxes !== null) {
          const slot = globalThis.__rt._boxes.get(buf);
          if (slot !== undefined && slot.$b[slot.$o] === buf) {
            return { $b: slot.$b, $o: slot.$o * es + byteOff, $s: es };
          }
        }
        return { $b: [buf], $o: byteOff, $s: es };
      }
      return addr;
    }
    if (elemSize === undefined) {
      if (byteOff % es === 0) return { $b: buf, $o: byteOff / es };
      return { $b: buf, $o: byteOff, $s: es };
    }
    if (elemSize === es) {
      if (byteOff % es === 0) return { $b: buf, $o: byteOff / es };
      return addr;
    }
    if (elemSize < es) {
      const nested = _resolve_nested_arr(buf, es, byteOff, elemSize);
      if (nested !== undefined) return nested;
    }
    if (elemSize === 1 && es > 1) {
      return { $b: buf, $o: byteOff, $s: es };
    }
    return addr;
  };
})();

globalThis.__rt._addrFree = Array.from({ length: 13 }, () => []);
let _addr_large_free = null;
function _addr_free_large(base, span) {
  if (span <= 0) return;
  if (base + span === globalThis.__rt._addrNext) {
    globalThis.__rt._addrNext = base;
    if (_addr_large_free !== null) {
      while (_addr_large_free.length > 0) {
        const last = _addr_large_free[_addr_large_free.length - 1];
        if (last[0] + last[1] === globalThis.__rt._addrNext) {
          globalThis.__rt._addrNext = last[0];
          _addr_large_free.pop();
        } else {
          break;
        }
      }
    }
    return;
  }
  if (_addr_large_free === null) {
    _addr_large_free = [[base, span]];
    return;
  }
  let lo = 0;
  let hi = _addr_large_free.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (_addr_large_free[mid][0] < base) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0) {
    const prev = _addr_large_free[lo - 1];
    if (prev[0] + prev[1] === base) {
      prev[1] += span;
      if (lo < _addr_large_free.length && prev[0] + prev[1] === _addr_large_free[lo][0]) {
        prev[1] += _addr_large_free[lo][1];
        _addr_large_free.splice(lo, 1);
      }
      if (prev[0] + prev[1] === globalThis.__rt._addrNext) {
        globalThis.__rt._addrNext = prev[0];
        _addr_large_free.pop();
      }
      return;
    }
  }
  if (lo < _addr_large_free.length && base + span === _addr_large_free[lo][0]) {
    _addr_large_free[lo][0] = base;
    _addr_large_free[lo][1] += span;
    return;
  }
  _addr_large_free.splice(lo, 0, [base, span]);
}
function _addr_alloc_large(span) {
  if (_addr_large_free === null || _addr_large_free.length === 0) return undefined;
  let bestIdx = -1;
  let bestSpan = 0;
  for (let i = 0; i < _addr_large_free.length; i++) {
    const cur = _addr_large_free[i];
    if (cur[1] === span) {
      const base = cur[0];
      _addr_large_free.splice(i, 1);
      return base;
    }
    if (cur[1] > span && (bestIdx === -1 || cur[1] < bestSpan)) {
      bestIdx = i;
      bestSpan = cur[1];
    }
  }
  if (bestIdx === -1) return undefined;
  const hit = _addr_large_free[bestIdx];
  const base = hit[0];
  hit[0] += span;
  hit[1] -= span;
  if (hit[1] === 4096) {
    _addr_large_free.splice(bestIdx, 1);
    globalThis.__rt._addrFree[12].push(hit[0]);
  }
  return base;
}
globalThis.__rt._addrHeap = new WeakMap();
let _has_minted_addrs = false;
globalThis.__rt._addrGone = typeof FinalizationRegistry === "function"
  ? new FinalizationRegistry((held) => {
    _addr_turn_regs = 0;
    _addr_turn_id += 1;
    _addr_reset_queued = false;
    // `held` is either `base + k` (for <=4KiB granules) or `{ base, span }` (for >4KiB buffers).
    if (typeof held === "number") {
      const k = held & 15;
      const base = held - k;
      if (globalThis.__rt._live_addrs !== null) {
        const cur = globalThis.__rt._live_addrs.byBase.get(base);
        if (cur !== undefined && cur.block === undefined && (cur.ref === undefined || cur.ref.deref() === undefined)) {
          globalThis.__rt._live_addrs.byBase.delete(base);
        }
      }
      if (globalThis.__rt._fn_addrs !== null) {
        const cur = globalThis.__rt._fn_addrs.get(base);
        if (cur !== undefined && (cur.ref === undefined || cur.ref.deref() === undefined)) {
          globalThis.__rt._fn_addrs.delete(base);
        }
      }
      globalThis.__rt._addrFree[k].push(base);
    } else {
      if (globalThis.__rt._live_addrs !== null) {
        const cur = globalThis.__rt._live_addrs.byBase.get(held.base);
        if (cur !== undefined && cur.block === undefined && (cur.ref === undefined || cur.ref.deref() === undefined)) {
          globalThis.__rt._live_addrs.byBase.delete(held.base);
          globalThis.__rt._live_addrs.large.delete(held.base);
        }
      }
      _addr_free_large(held.base, held.span);
    }
  })
  : undefined;
let _addr_turn_regs = 0;
let _addr_turn_id = 0;
let _addr_reset_queued = false;
let _addr_unexposed = null;

// _addr_mint(key, es, expose, existingBase): a base for `key`, whose elements are
// `es` bytes each: a free granule of its size, or a fresh one from the bump pointer.
// When `existingBase` is provided (lazy upgrade from strict-provenance `expose === 0`
// to `expose_provenance`), skips allocation and only registers into `_live_addrs`.
globalThis.__rt._addr_mint = (key, es, expose, existingBase) => {
  const free = globalThis.__rt._addrFree;
  const block = globalThis.__rt._blk_get(key);
  const isFn = typeof key === "function";
  const elemSize = block !== undefined ? block.es : (es > 0 ? es : 1);
  const bytes = block !== undefined ? block.bytes
    : (isFn ? 1 : (typeof key.length === "number" ? key.length : 1) * elemSize);
  const reqAlign = block !== undefined && block.align > 16 ? block.align : 16;
  const addrTop = globalThis.__rt._w2 !== null && globalThis.__rt._w2.active ? 2147483648 : 4294967296;
  let k = 4;
  let span;
  let base = existingBase;
  let registered = existingBase !== undefined;
  if (bytes > 4096 || reqAlign > 4096) {
    const gran = reqAlign > 4096 ? reqAlign : 4096;
    span = Math.ceil((bytes > 0 ? bytes : 1) / gran) * gran;
    if (base === undefined) {
      base = gran === 4096 ? _addr_alloc_large(span) : undefined;
      if (base === undefined) {
        base = globalThis.__rt._addrNext;
        while (base % gran !== 0) {
          let j = 4;
          while (j + 1 < 12 && base % (1 << (j + 1)) === 0) j++;
          const step = 1 << j;
          if (base + step <= Math.ceil(base / gran) * gran) {
            free[j].push(base);
            base += step;
          } else {
            const rem = Math.ceil(base / gran) * gran - base;
            if (rem > 4096) _addr_free_large(base, rem);
            base += rem;
          }
        }
        const zst = globalThis.__rt._zst_addr;
        if (base <= zst && base + span > zst) {
          const gap = zst - base;
          if (gap === 4096) free[12].push(base);
          else if (gap > 4096) _addr_free_large(base, gap);
          base = Math.ceil((zst + 4096) / gran) * gran;
        }
        if (base + span > addrTop) {
          throw __rt.abort_error(new Error("mires: the 32-bit synthetic address space is exhausted"));
        }
        globalThis.__rt._addrNext = base + span;
      }
    }
  } else {
    while (k < 12 && ((1 << k) < bytes || (1 << k) < reqAlign)) k++;
    span = 1 << k;
    if (base === undefined) {
      base = free[k].pop();
      if (base === undefined) {
        base = globalThis.__rt._addrNext;
        while (base % span !== 0) {
          let j = 4;
          while (j + 1 < k && base % (1 << (j + 1)) === 0) j++;
          free[j].push(base);
          base += 1 << j;
        }
        // Never hand out the shared zero-sized address (see `addr`).
        if (base === globalThis.__rt._zst_addr) base += 4096;
        if (base + span > addrTop) {
          throw __rt.abort_error(new Error("mires: the 32-bit synthetic address space is exhausted"));
        }
        globalThis.__rt._addrNext = base + span;
      }
    }
  }
  if (existingBase === undefined) {
    globalThis.__rt._addrs.set(key, base);
    _has_minted_addrs = true;
    globalThis.__rt._addr_on_grow = globalThis.__rt._addr_release;
    globalThis.__rt._addr_on_transfer = globalThis.__rt._addr_transfer;
    if (block !== undefined) {
      globalThis.__rt._addrHeap.set(key, span > 4096 ? -span : k);
    } else if (globalThis.__rt._addrGone !== undefined) {
      // When `resolve_addr` is inactive or the caller is strict-provenance (`expose === 0`,
      // e.g. `core::ptr::addr` / `ub_checks::maybe_is_nonoverlapping`), defer FinalizationRegistry
      // registration for small (<=4KiB) non-heap objects until `_addrNext` crosses 1 GiB and skip
      // `new WeakRef(key)` so V8's `KeepDuringJob` never pins temporary buffers across a sync turn.
      const needReclaim =
        span > 4096 ||
        globalThis.__rt._addrNext > 0x40000000 ||
        (_has_resolve_addr && globalThis.__rt._need_live_addrs && (expose !== 0 || isFn)) ||
        (_has_resolve_fn_addr && isFn);
      if (needReclaim && (span > 4096 || _addr_turn_regs < 262144)) {
        _addr_turn_regs += 1;
        globalThis.__rt._addrGone.register(key, span > 4096 ? { base, span } : base + k);
        registered = true;
        if (!_addr_reset_queued) {
          _addr_reset_queued = true;
          const reset = () => {
            _addr_turn_regs = 0;
            _addr_turn_id += 1;
            _addr_reset_queued = false;
          };
          if (typeof setTimeout === "function") {
            const t = setTimeout(reset, 0);
            if (t && typeof t.unref === "function") t.unref();
          } else if (typeof Promise === "function") {
            Promise.resolve().then(reset);
          }
        }
      }
    }
  }
  if (_has_resolve_fn_addr) {
    if (isFn) {
      if (globalThis.__rt._fn_addrs === null) globalThis.__rt._fn_addrs = new Map();
      const fnEntry = typeof WeakRef === "function" ? { ref: new WeakRef(key) } : { fn: key };
      globalThis.__rt._fn_addrs.set(base, fnEntry);
    } else if (existingBase === undefined && globalThis.__rt._fn_addrs !== null) {
      globalThis.__rt._fn_addrs.delete(base);
    }
  }
  if (_has_resolve_addr && globalThis.__rt._need_live_addrs) {
    if (expose === 0 && !isFn) {
      if (existingBase === undefined) {
        if (_addr_unexposed === null) _addr_unexposed = new WeakSet();
        _addr_unexposed.add(key);
      }
    } else {
      if (globalThis.__rt._live_addrs === null) {
        globalThis.__rt._live_addrs = { byBase: new Map(), large: new Map(), nhPruneAt: 1024, lastPruneTurn: -1 };
      }
      const live = globalThis.__rt._live_addrs;
      const end = base + (bytes > 0 ? bytes : 1);
      if (block !== undefined) {
        const entry = { base, end, span, block, buf: key };
        live.byBase.set(base, entry);
        if (span > 4096) live.large.set(base, entry);
      } else {
        if (typeof WeakRef === "function" && live.byBase.size >= live.nhPruneAt && live.lastPruneTurn !== _addr_turn_id) {
          live.lastPruneTurn = _addr_turn_id;
          for (const [b, e] of live.byBase) {
            if (e.ref !== undefined && e.ref.deref() === undefined) {
              live.byBase.delete(b);
              if (e.span > 4096) live.large.delete(b);
              if (e.unreg !== undefined) {
                const u = e.unreg;
                e.unreg = undefined;
                if (u >= 0) free[u].push(b);
                else _addr_free_large(b, -u);
              }
            }
          }
          live.nhPruneAt = live.byBase.size < 512 ? 1024 : live.byBase.size * 2;
        }
        const isObj = !Array.isArray(key) && !ArrayBuffer.isView(key);
        const entry = typeof WeakRef === "function"
          ? { base, end, span, es: elemSize, isObj, ref: new WeakRef(key) }
          : { base, end, span, es: elemSize, isObj, buf: key };
        if (!registered) entry.unreg = span > 4096 ? -span : k;
        live.byBase.set(base, entry);
        if (span > 4096) live.large.set(base, entry);
      }
    }
  }
  return base;
};

globalThis.__rt._addr_on_grow = null;
const _nv_keep_sym = Symbol("mires.nv_keep");
globalThis.__rt._addr_on_transfer = null;
globalThis.__rt._addr_transfer = (src, dst) => {
  if (!_has_minted_addrs) return;
  const base = globalThis.__rt._addrs.get(src);
  if (base === undefined) return;
  globalThis.__rt._addrs.set(dst, base);
  if (_addr_unexposed !== null && _addr_unexposed.has(src)) _addr_unexposed.add(dst);
  try {
    Object.defineProperty(dst, _nv_keep_sym, { value: src });
  } catch (_) {}
  if (globalThis.__rt._live_addrs !== null) {
    const entry = globalThis.__rt._live_addrs.byBase.get(base);
    if (entry !== undefined && entry.block === undefined) {
      if (entry.ref !== undefined && typeof WeakRef === "function") entry.ref = new WeakRef(dst);
      else entry.buf = dst;
      entry.isObj = !Array.isArray(dst) && !ArrayBuffer.isView(dst);
      if (ArrayBuffer.isView(dst) && dst.BYTES_PER_ELEMENT) entry.es = dst.BYTES_PER_ELEMENT;
    }
  }
};

// _addr_release(buf, bytes): gives a heap block's granule back. `dealloc` calls
// it without `bytes`; `realloc` calls it with the new size, and it acts only if
// the block grew past its granule/span: the block then takes a base at its new
// size the next time it is asked, because otherwise its addresses would run into
// its neighbours'. Rust lets a reallocation move, so the old address ending with
// it is no change of meaning.
globalThis.__rt._addr_release = (buf, bytes) => {
  if (!_has_minted_addrs) return;
  const meta = globalThis.__rt._addrHeap.get(buf);
  if (meta === undefined) {
    if (bytes !== undefined) {
      const base = globalThis.__rt._addrs.get(buf);
      if (base !== undefined) {
        if (globalThis.__rt._live_addrs !== null) {
          const entry = globalThis.__rt._live_addrs.byBase.get(base);
          if (entry !== undefined && entry.block === undefined) {
            globalThis.__rt._live_addrs.byBase.delete(base);
            if (entry.span > 4096) globalThis.__rt._live_addrs.large.delete(base);
          }
        }
        globalThis.__rt._addrs.delete(buf);
        if (_addr_unexposed !== null) _addr_unexposed.delete(buf);
      }
    }
    return;
  }
  const span = meta < 0 ? -meta : (1 << meta);
  const base = globalThis.__rt._addrs.get(buf);
  if (bytes !== undefined && bytes >= 0 && bytes <= span) {
    if (globalThis.__rt._live_addrs !== null && base !== undefined) {
      const entry = globalThis.__rt._live_addrs.byBase.get(base);
      if (entry !== undefined) entry.end = base + (bytes > 0 ? bytes : 1);
    }
    return;
  }
  globalThis.__rt._addrHeap.delete(buf);
  if (_addr_unexposed !== null) _addr_unexposed.delete(buf);
  if (globalThis.__rt._live_addrs !== null && base !== undefined) {
    globalThis.__rt._live_addrs.byBase.delete(base);
    if (span > 4096) globalThis.__rt._live_addrs.large.delete(base);
  }
  if (meta >= 0) {
    globalThis.__rt._addrFree[meta].push(base);
  } else {
    _addr_free_large(base, span);
  }
  if (bytes !== undefined) globalThis.__rt._addrs.delete(buf);
};

// ptr_is_null(ptr, size): exact boolean `(addr(ptr, size) >>> 0) === 0`, without
// minting a synthetic address for live `{ buf: Array, off }` pointers on the fast path.
globalThis.__rt.ptr_is_null = (ptr, size = 1) => {
  while (ptr !== null && ptr !== undefined && typeof ptr === "object" && ptr.$pr !== undefined) {
    if (ptr.$ps !== undefined) size = ptr.$ps;
    ptr = ptr.$pr;
  }
  if (typeof ptr === "number") return (ptr >>> 0) === 0;
  if (ptr === null) return true;
  if (ptr === undefined) return false;
  if (typeof ptr === "object" && typeof ptr.$b === "object" && ptr.$b !== null) {
    if (ptr.$o === 0 || ptr.$o === undefined || typeof ptr.$o === "string") return false;
    const step = ptr.$s !== undefined ? 1 : ptr.$es === undefined ? size : ptr.$es;
    if (
      typeof ptr.$o === "number" &&
      ptr.$o >= 0 &&
      ptr.$o <= 65536 &&
      globalThis.__rt._addrNext < 2147483648 &&
      typeof step === "number" &&
      step >= 0 &&
      step <= 1024
    ) {
      return false;
    }
  }
  return (globalThis.__rt.addr(ptr, size, 0) >>> 0) === 0;
};

