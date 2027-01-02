// A bare aggregate has no parent slot. Reuse the same slot for every raw
// pointer to that object so address comparisons and writes agree.
//
// Symbol-backed with lazy WeakMap fallback for non-extensible/frozen keys:
// non-enumerable Symbol property avoids WeakMap/EphemeronHashTable overhead on
// hot lookups while staying invisible to `Object.keys`, `for..in`, `JSON.stringify`,
// `{ ...obj }`, `Object.assign`, and `assert.deepStrictEqual`. Checking
// `v.$b[v.$o] === k` on reads avoids `hasOwnProperty` on the hot path while
// keeping prototype children and stale slots distinct.
// Symbol property mode for `_boxes` and `_offset0_of`: `false` uses non-enumerable
// `Object.defineProperty` (invisible to `assert.deepStrictEqual` / `{ ...obj }`);
// `true` uses direct strict-mode `k[_sym] = v` (~28x faster when no identity-exported
// aggregate can be boxed). Specialized by `mires-runtime` under `BoxSymMode::FastDirect`.
globalThis.__rt._fast_sym = false;

// Guard `_boxes.peek_child` behind a `WeakSet` (`_box_tracked`) populated in
// `_box_set_obj` so `__rt.overwrite` never invokes a user JS `Proxy` `get` trap
// on untracked children. Specialized to `false` by `mires-runtime` when
// `__rt.overwrite` is unreachable or whole-program analysis proves no external
// host JS object / `Proxy` can enter Rust storage.
globalThis.__rt._box_child_proxy_guard = true;

globalThis.__rt._boxes = {
  get: (k) => {
    if (k === null || (typeof k !== "object" && typeof k !== "function")) return undefined;
    if (_box_fb !== null) {
      const fv = _box_fb.get(k);
      if (fv !== undefined) return fv;
    }
    const v = k[_box_sym];
    return v !== undefined && v.$b !== undefined && v.$b[v.$o] === k ? v : undefined;
  },
  peek: (k) => {
    if (k === null || (typeof k !== "object" && typeof k !== "function")) return undefined;
    if (_box_fb !== null) {
      const fv = _box_fb.get(k);
      if (fv !== undefined) return fv;
    }
    return k[_box_sym];
  },
  peek_child: (k) => {
    if (globalThis.__rt._box_child_proxy_guard) {
      if (_box_tracked === null || !_box_tracked.has(k)) return undefined;
    }
    if (_box_fb !== null) {
      const fv = _box_fb.get(k);
      if (fv !== undefined) return fv;
    }
    return k[_box_sym];
  },
  has: (k) => {
    if (k === null || (typeof k !== "object" && typeof k !== "function")) return false;
    if (_box_fb !== null && _box_fb.has(k)) return true;
    const v = k[_box_sym];
    return v !== undefined && v.$b !== undefined && v.$b[v.$o] === k;
  },
  set(k, v) {
    if (k !== null && (typeof k === "object" || typeof k === "function")) {
      if (_box_fb === null && k[_box_sym] === v) return this;
      _box_set_obj(k, v);
    }
    return this;
  },
  delete: (k) => {
    "use strict";
    if (k === null || (typeof k !== "object" && typeof k !== "function")) return false;
    if (_box_tracked !== null) _box_tracked.delete(k);
    const removed = _box_fb !== null && _box_fb.delete(k);
    if (k[_box_sym] !== undefined && _box_has.call(k, _box_sym)) {
      try {
        k[_box_sym] = undefined;
        return true;
      } catch (_) {}
    }
    return removed;
  },
};
const _box_sym = Symbol("mires.box");
const _box_has = Object.prototype.hasOwnProperty;
const _box_desc = globalThis.__rt._fast_sym
  ? null
  : { value: undefined, writable: true, configurable: true };
let _box_fb = null;
let _box_tracked = null;
function _box_get_fb(k) {
  const fv = _box_fb.get(k);
  return fv !== undefined ? fv : k[_box_sym];
}
function _box_set_obj(k, v) {
  "use strict";
  if (globalThis.__rt._box_child_proxy_guard) {
    if (
      v !== undefined &&
      v !== null &&
      v.$b !== undefined &&
      !(_has_boxed && globalThis.__rt._boxed.has(v.$b))
    ) {
      if (_box_tracked === null) _box_tracked = new WeakSet();
      _box_tracked.add(k);
    }
  }
  if (globalThis.__rt._fast_sym) {
    try {
      k[_box_sym] = v;
      if (_box_fb !== null) _box_fb.delete(k);
      return;
    } catch (_) {}
  } else {
    if (k[_box_sym] !== undefined && _box_has.call(k, _box_sym)) {
      try {
        k[_box_sym] = v;
        if (_box_fb !== null) _box_fb.delete(k);
        return;
      } catch (_) {}
    } else {
      try {
        _box_desc.value = v;
        Object.defineProperty(k, _box_sym, _box_desc);
        _box_desc.value = undefined;
        return;
      } catch (_) {
        _box_desc.value = undefined;
      }
    }
  }
  if (_box_fb === null) _box_fb = new WeakMap();
  _box_fb.set(k, v);
}
// The buffers this made, so that `_put` can tell the one place that stands for a
// local from an element of a real buffer. See `_put`. Every `slot.$b` is a fresh
// extensible 1-element JS array created in `box`, so a direct Symbol tag needs no WeakSet.
globalThis.__rt._boxed = (() => {
  const _sym = Symbol("mires.boxed");
  return {
    add: (b) => { b[_sym] = true; },
    has: (b) => b != null && b[_sym] === true,
  };
})();
let _has_boxed = false;
globalThis.__rt.box = (value) => {
  if (value !== null && (typeof value === "object" || typeof value === "function")) {
    let slot = _box_fb === null ? value[_box_sym] : _box_get_fb(value);
    if (
      slot !== undefined &&
      slot.$b !== undefined &&
      slot.$b[slot.$o] === value
    ) {
      return slot;
    }
    const arr = [value];
    globalThis.__rt._boxed.add(arr);
    slot = { $b: arr, $o: 0 };
    _box_set_obj(value, slot);
    _has_boxed = true;
    return slot;
  }
  const arr = [value];
  globalThis.__rt._boxed.add(arr);
  _has_boxed = true;
  return { $b: arr, $o: 0 };
};

globalThis.__rt._track_elem = (buf, idx, es) => {
  const v = buf[idx];
  if (
    v !== null && typeof v === "object" &&
    globalThis.__rt._boxes !== null &&
    !(_has_boxed && globalThis.__rt._boxed.has(buf))
  ) {
    const cur = _box_fb === null ? v[_box_sym] : _box_get_fb(v);
    if (cur !== undefined) {
      if (cur.$b === buf && cur.$o === idx) {
        if (cur.$es !== undefined || cur.$s !== undefined || !(es > 1)) return v;
        _box_set_obj(v, { $b: buf, $o: idx, $es: es });
        return v;
      }
      if (cur.$b !== undefined && cur.$b[cur.$o] === v) return v;
    }
    _box_set_obj(v, { $b: buf, $o: idx, $es: es > 1 ? es : undefined });
  }
  return v;
};

globalThis.__rt._track_field = (obj, key, bo, ps, parent) => {
  if (obj === null || typeof obj !== "object") return obj[key];
  const v = obj[key];
  if (_box_fb === null && v !== null && typeof v === "object") {
    const cur = v[_box_sym];
    if (cur !== undefined && cur.$b === obj && cur.$o === key && cur.$bo !== undefined) {
      if (parent === undefined) return v;
      const pcur = obj[_box_sym];
      if (
        pcur !== undefined &&
        (pcur === parent ||
          (pcur.$b !== undefined &&
            pcur.$b[pcur.$o] === obj &&
            !(_has_boxed && globalThis.__rt._boxed.has(pcur.$b))))
      ) {
        return v;
      }
    }
  }
  if (v !== undefined && typeof key === "string" && !_box_has.call(obj, key)) {
    return undefined;
  }
  if (globalThis.__rt._boxes !== null) {
    if (parent !== undefined && parent !== null && typeof parent === "object" && parent.$b !== undefined) {
      const pcur = _box_fb === null ? obj[_box_sym] : _box_get_fb(obj);
      if (
        pcur === undefined ||
        pcur.$b === undefined ||
        pcur.$b[pcur.$o] !== obj ||
        (pcur !== parent &&
          _has_boxed &&
          globalThis.__rt._boxed.has(pcur.$b) &&
          !globalThis.__rt._boxed.has(parent.$b))
      ) {
        _box_set_obj(obj, parent);
      }
    }
    if (v !== null && typeof v === "object") {
      const cur = _box_fb === null ? v[_box_sym] : _box_get_fb(v);
      if (cur !== undefined) {
        if (cur.$b === obj && cur.$o === key) {
          if (cur.$bo !== undefined) return v;
        } else if (
          cur.$b !== undefined &&
          cur.$b[cur.$o] === v &&
          !(_has_boxed && globalThis.__rt._boxed.has(cur.$b))
        ) {
          return v;
        }
      }
      _box_set_obj(
        v,
        { $b: obj, $o: key, $f: 1, $bo: bo, $ps: ps !== undefined && ps > 16 ? ps : undefined },
      );
    }
  }
  return v;
};

// A pointer projected into a non-zero-sized field at layout offset zero. The
// slot keeps the original containing pointer and its element size because the
// two pointers have the same address even though their JavaScript places and
// pointee sizes differ.
globalThis.__rt.prefix = (p, key, size) => {
  if (p === null || typeof p !== "object" || !("$b" in p)) {
    throw __rt.abort_error(new Error(
      "mires: a zero-offset aggregate field was projected from a pointer without a slot",
    ));
  }
  return { $b: p.$b[p.$o], $o: key, $pr: p, $ps: size };
};

// The inverse of `prefix`. Checking the retained field key keeps a standalone
// value from being treated as a larger containing aggregate.
globalThis.__rt.unproject = (p, key, fromSize, toSize) => {
  const hit = _unproject_step_chain(p, key);
  if (hit !== undefined) return hit;
  if (
    fromSize > 0 && toSize > 0 &&
    p !== null && typeof p === "object" && p.$s === undefined && p.$w === undefined &&
    p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number"
  ) {
    return {
      $b: globalThis.__rt._unscale_refuse_view(
        p.$b,
        p.$o * fromSize,
        toSize,
        fromSize,
        false,
        "mires: this pointer does not name the required zero-offset aggregate field",
      ),
      $o: 0,
    };
  }
  throw __rt.abort_error(new Error(
    "mires: this pointer does not name the required zero-offset aggregate field",
  ));
};
function _unproject_step_chain(p, keyOrKeys) {
  const isArr = Array.isArray(keyOrKeys);
  const len = isArr ? keyOrKeys.length : 1;
  if (len === 0) return undefined;
  let cur = p;
  for (let i = 0; i < len; i++) {
    const k = isArr ? keyOrKeys[i] : keyOrKeys;
    if (
      cur === null || typeof cur !== "object" ||
      cur.$s !== undefined || cur.$w !== undefined
    ) {
      return undefined;
    }
    if (
      globalThis.__rt._pod_elem_view_of !== null &&
      typeof cur.$o === "number" &&
      cur.$b !== null && typeof cur.$b === "object"
    ) {
      const pev = globalThis.__rt._pod_elem_view_of.get(cur.$b);
      if (pev !== undefined && pev.p0 !== null && pev.p0.length > 0 && i + pev.p0.length <= len) {
        const path0 = pev.p0;
        let match = true;
        for (let j = 0; j < path0.length; j++) {
          const want = isArr ? keyOrKeys[i + j] : keyOrKeys;
          if (path0[path0.length - 1 - j] !== want) {
            match = false;
            break;
          }
        }
        if (match) {
          if (pev.key !== undefined) {
            if (cur.$o !== 0) return undefined;
            cur = cur.$pr !== undefined
              ? { $b: pev.buf, $o: pev.key, $pr: cur.$pr, $ps: cur.$ps }
              : { $b: pev.buf, $o: pev.key, $f: 1, $bo: pev.bo, $ps: pev.ps };
            i += path0.length - 1;
            continue;
          }
          if (pev.count > 0 && cur.$o % pev.count === 0) {
            cur = { $b: pev.buf, $o: cur.$o / pev.count };
            i += path0.length - 1;
            continue;
          }
        }
      }
    }
    if (k === null) {
      if (
        cur.$o !== 0 ||
        cur.$b === null || typeof cur.$b !== "object" ||
        (_has_boxed && globalThis.__rt._boxed.has(cur.$b)) ||
        !(Array.isArray(cur.$b) || ArrayBuffer.isView(cur.$b))
      ) {
        return undefined;
      }
      if (cur.$pr !== undefined) {
        cur = cur.$pr;
        continue;
      }
      const slot = globalThis.__rt._boxes !== null
        ? globalThis.__rt._boxes.get(cur.$b)
        : undefined;
      const validSlot =
        slot !== undefined && slot.$b !== undefined && slot.$b[slot.$o] === cur.$b;
      if (i + 1 < len) {
        if (!validSlot) return undefined;
        cur = slot;
        continue;
      }
      return validSlot ? slot : globalThis.__rt.box(cur.$b);
    }
    if (
      globalThis.__rt._field_view_of !== null &&
      cur.$o === 0 &&
      cur.$b !== null && typeof cur.$b === "object"
    ) {
      const fv = globalThis.__rt._field_view_of.get(cur.$b);
      if (fv !== undefined) {
        cur = cur.$pr !== undefined
          ? { $b: fv.obj, $o: fv.key, $pr: cur.$pr, $ps: cur.$ps }
          : { $b: fv.obj, $o: fv.key, $f: fv.f ? 1 : undefined, $bo: fv.bo, $ps: fv.ps };
      }
    }
    if (cur.$o !== k) {
      return undefined;
    }
    if (cur.$pr !== undefined) {
      cur = cur.$pr;
      continue;
    }
    if (
      (cur.$bo === undefined || cur.$bo === 0) &&
      cur.$b !== null && typeof cur.$b === "object"
    ) {
      const parentObj = cur.$b;
      if (_has_boxed && globalThis.__rt._boxed.has(parentObj)) return undefined;
      if (typeof k === "string") {
        if (!Object.prototype.hasOwnProperty.call(parentObj, k)) return undefined;
      } else if (typeof k === "number") {
        if (
          (cur.$f !== 1 && cur.$bo !== 0) ||
          ArrayBuffer.isView(parentObj) ||
          !Object.prototype.hasOwnProperty.call(parentObj, k)
        ) {
          return undefined;
        }
      } else {
        return undefined;
      }
      const slot = globalThis.__rt._boxes !== null
        ? globalThis.__rt._boxes.get(parentObj)
        : undefined;
      const validSlot =
        slot !== undefined && slot.$b !== undefined && slot.$b[slot.$o] === parentObj;
      if (i + 1 < len) {
        if (!validSlot) return undefined;
        cur = slot;
        continue;
      }
      return validSlot ? slot : globalThis.__rt.box(parentObj);
    }
    return undefined;
  }
  return cur;
}

// A record with a `buf` key whose value is undefined: what the *strict* offset
// builds when it is handed an address rather than a slot, which is Rust's
// undefined behaviour (`ptr::add` requires a pointer into an allocation) and
// this model's one silent-wrongness risk. The three operations that would
// otherwise answer about `undefined` and `NaN` -- an address, an equality, an
// ordering -- say so instead. The wrapping offset (`__rt.offset`) is the form
// Rust does allow on an address, and it never builds one of these.
//
// The test is the *key*, not the value: a slot always has a buffer, so a `buf`
// property that is there and undefined can only have come from `p.buf` on
// something that had none.
globalThis.__rt._named = (p, op) => {
  if (p !== null && typeof p === "object" && p.$b === undefined && "$b" in p) {
    throw __rt.abort_error(new Error(
      "mires: `" + op + "` on a pointer that was offset from an address with no " +
        "provenance",
    ));
  }
};

// ---------------------------------------------------------------------------
// The dangling pointer
// ---------------------------------------------------------------------------
//
// `NonNull::dangling()` is an alignment held as a bare number, which is what
// `addr` reserves every address below 4096 for. That worked for as long as such
// a pointer was only ever compared against null -- and it is not. A collection
// that has never allocated holds one as its data pointer, so `Vec::new()`
// followed by `for x in &v` builds a fat pointer out of it (`{ buf: p.buf,
// off: p.off, len: 0 }` over a number) and gets `{ buf: undefined, off:
// undefined }`. `slice::Iter` then offsets that by the length, producing the
// poisoned `{ buf: undefined, off: NaN }` record `_named` refuses -- so
// iterating an empty `Vec` threw, on a program that is perfectly sound Rust.
//
// The fix is to give the dangling pointer a buffer of its own the moment it is
// cast to elements, rather than to teach every consumer about numbers. It is a
// FROZEN EMPTY ARRAY, one per alignment, so:
//
//   * two dangling pointers of the same alignment compare EQUAL (same buffer,
//     same offset), which is what makes `iter.ptr === iter.end` terminate the
//     loop on the first test;
//   * the strict offset builds `{ buf: <that array>, off: 0 + n }` rather than
//     a poisoned record, so nothing downstream has to know;
//   * `_named` keeps its job. The poisoned shape can still be built -- by
//     offsetting a real `without_provenance` address, which is the case Rust
//     genuinely forbids -- and that is now the ONLY way to build one, which is
//     what makes the refusal mean something.
//
// A dangling pointer is not dereferenceable, and the empty array is why: there
// is no element at any index. A program that reads one is already undefined
// behaviour in Rust, and reads `undefined` here rather than throwing. That is
// the one thing this trades away, and it is traded for `for x in v` over a
// `Vec` that has never allocated, which is ordinary code.
//
// `0` is not converted: that is `null()`, and `is_null()` is `addr(p) === 0`.
globalThis.__rt._dangling_bufs = [];
// buffer -> the alignment it is the dangling pointer for, so `addr` can answer
// with the alignment the model promises rather than a synthetic base.
globalThis.__rt._dangling_of = new WeakMap();
let _has_dangling = false;

globalThis.__rt._dangling = (align) => {
  let buf = globalThis.__rt._dangling_bufs[align];
  if (buf === undefined) {
    buf = Object.freeze([]);
    globalThis.__rt._dangling_bufs[align] = buf;
    globalThis.__rt._dangling_of.set(buf, align);
    _has_dangling = true;
  }
  return { $b: buf, $o: 0 };
};

// Per-view non-enumerable symbol tag placed ONLY on runtime-owned exotic view
// objects (never on user structs, plain arrays, or plain heap blocks), allowing
// hot memory/pointer paths to stay fast for plain buffers even when views exist.
globalThis.__rt._view_sym = Symbol("mires.view");
let _has_views = false;
let _has_exotic_blocks = false;
let _fp_meta = null;
function _mk_fp(fp, fk, delta, s, origBo, origPs, origF) {
  const out = s !== undefined
    ? { $b: undefined, $fp: fp, $fk: fk, $bo: delta, $s: s }
    : { $b: undefined, $fp: fp, $fk: fk, $bo: delta };
  if (origBo !== undefined || origPs !== undefined || origF) {
    if (_fp_meta === null) _fp_meta = new WeakMap();
    _fp_meta.set(out, { bo: origBo, ps: origPs, f: !!origF });
  }
  return out;
}

function _tag_view(v) {
  _has_views = true;
  if (globalThis.__rt._fast_sym) {
    v[globalThis.__rt._view_sym] = 1;
  } else {
    Object.defineProperty(v, globalThis.__rt._view_sym, { value: 1 });
  }
  return v;
}

// Optional lazy byte-view dispatch table installed by `_bv_enable` when a
// program may observe wider storage as bytes. Stays `null` (and is constant-
// folded away in lexical ESM mode) for programs that never form wide byte views.
globalThis.__rt._bv = null;

// Optional lazy World-2 fixed-length linear ArrayBuffer heap dispatch table
// installed by `_w2_enable`. Stays `null` (and is constant-folded away in
// lexical ESM mode) for pure World-1 programs.
globalThis.__rt._w2 = null;

// Raw slice metadata can describe an allocator's uninitialized byte block, or a
// byte slice over wider storage (`byte` is 1 for u8, -1 for i8).
// Kept tiny so V8 TurboFan inlines the common object-buffer fast path and can
// escape-analyze the returned `{ $b, $o, $l }` record.
globalThis.__rt.slice_from_parts = (p, len, byte) => {
  if (p && typeof p === "object") {
    const b = p.$b;
    if (
      b &&
      typeof b === "object" &&
      typeof p.$o === "number" &&
      !(p.$s || p.$w || p.$f || p.$es || p.$pr) &&
      p.$bo === undefined
    ) {
      if (
        (_has_views && b[globalThis.__rt._view_sym]) ||
        (byte && _has_exotic_blocks)
      )
        return _slice_from_parts_slow(p, len, byte);
      return { $b: b, $o: p.$o, $l: len };
    }
  }
  return _slice_from_parts_slow(p, len, byte);
};
function _slice_from_parts_slow(p, len, byte) {
  if (
    byte === 0 &&
    p !== null &&
    typeof p === "object" &&
    p.$s !== undefined &&
    p.$fp === undefined &&
    p.$b !== null &&
    typeof p.$b === "object"
  ) {
    return { $b: p.$b, $o: p.$o, $l: len, $s: p.$s };
  }
  const isByte = byte !== undefined && byte !== 0;
  if (p === undefined) {
    let buf = globalThis.__rt._dangling_bufs[0];
    if (buf === undefined) {
      buf = Object.freeze([]);
      globalThis.__rt._dangling_bufs[0] = buf;
      globalThis.__rt._dangling_of.set(buf, globalThis.__rt._zst_addr);
      _has_dangling = true;
    }
    return { $b: buf, $o: 0, $l: len };
  }
  if (p === null) {
    return { $b: 0, $o: 0, $l: len };
  }
  if (typeof p === "object" && !("$b" in p)) {
    return { $b: p, $o: 0, $l: len };
  }
  if (typeof p === "number") {
    if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && (p | 0) < 0) {
      return globalThis.__rt._w2.slice(p, len, isByte ? byte : undefined);
    }
    if (p > 0 && p < 4096) {
      if (globalThis.__rt._bv !== null && isByte) {
        p = globalThis.__rt._dangling(p);
      } else {
        let buf = globalThis.__rt._dangling_bufs[p];
        if (buf === undefined) {
          buf = Object.freeze([]);
          globalThis.__rt._dangling_bufs[p] = buf;
          globalThis.__rt._dangling_of.set(buf, p);
          _has_dangling = true;
        }
        return { $b: buf, $o: 0, $l: len };
      }
    } else if (len > 0 && globalThis.__rt._live_addrs !== null && p >= 4096) {
      const resolved = globalThis.__rt.resolve_addr(p, isByte ? 1 : undefined);
      if (typeof resolved === "object" && resolved !== null) p = resolved;
      else return { $b: p, $o: 0, $l: len };
    } else return { $b: p, $o: 0, $l: len };
  } else if (p !== null && typeof p === "object" && typeof p.$b === "number" && p.$pr === undefined) {
    const a = (p.$b + (typeof p.$o === "number" ? p.$o * (p.$s !== undefined ? 1 : p.$es || 1) : 0)) >>> 0;
    if (a > 0 && a < 4096) p = globalThis.__rt._dangling(a);
    else if (len > 0 && globalThis.__rt._live_addrs !== null && a >= 4096) {
      const resolved = globalThis.__rt.resolve_addr(a, isByte ? 1 : undefined);
      if (typeof resolved === "object" && resolved !== null) p = resolved;
      else return { $b: a, $o: 0, $l: len };
    } else return { $b: a, $o: 0, $l: len };
  }
  if (p.$fp !== undefined) {
    let cur = p;
    for (let depth = 0; depth < 16 && cur.$fp !== undefined; depth++) {
      if (cur.$fp === null || typeof cur.$fp !== "object") {
        break;
      }
      const fval = cur.$fp[cur.$fk];
      const fslot =
        globalThis.__rt._boxes !== null && fval !== null && fval !== undefined && typeof fval === "object"
          ? globalThis.__rt._boxes.get(fval)
          : undefined;
      const fm = _fp_meta !== null ? _fp_meta.get(cur) : undefined;
      const matchBo =
        (fslot !== undefined && fslot.$f === 1 && fslot.$bo !== undefined && fslot.$bo === -cur.$bo) ||
        (fm !== undefined && fm.bo !== undefined && fm.bo === -cur.$bo);
      if (!matchBo) {
        break;
      }
      let parentSlot = globalThis.__rt._boxes !== null ? globalThis.__rt._boxes.get(cur.$fp) : undefined;
      if (parentSlot === undefined) {
        const b = [cur.$fp];
        if (globalThis.__rt._boxed !== null) {
          globalThis.__rt._boxed.add(b);
          _has_boxed = true;
        }
        parentSlot = { $b: b, $o: 0 };
      }
      if (
        parentSlot === cur ||
        (parentSlot !== null && typeof parentSlot === "object" && parentSlot.$fp === cur.$fp)
      ) {
        break;
      }
      if (parentSlot === null || typeof parentSlot !== "object" || parentSlot.$fp === undefined) {
        return globalThis.__rt.slice_from_parts(parentSlot, len, byte);
      }
      cur = parentSlot;
    }
    return { $b: cur.$b, $o: cur.$o, $l: len, $fp: cur.$fp, $fk: cur.$fk, $bo: cur.$bo, $s: cur.$s };
  }
  if (p.$s !== undefined) {
    if (len > 0 && byte !== 0) {
      throw __rt.abort_error(new Error("mires: cannot view " + p.$s + "-byte non-scalar elements as a byte slice"));
    }
    if (
      byte !== 0 &&
      p.$b !== null &&
      typeof p.$b === "object" &&
      typeof p.$o === "number" &&
      p.$o !== 0
    ) {
      let sb = p.$b;
      if (_has_boxed && globalThis.__rt._boxed.has(sb) && sb[0] !== null && typeof sb[0] === "object") {
        sb = sb[0];
      }
      return {
        $b: globalThis.__rt._field_view(sb, "\0s:" + p.$o, p.$o, false, p.$s),
        $o: 0,
        $l: len,
      };
    }
    return { $b: p.$b, $o: p.$o, $l: len, $s: p.$s };
  }
  if (globalThis.__rt._unscale_refuse_of !== null && p.$b !== null && typeof p.$b === "object") {
    const ur = globalThis.__rt._unscale_refuse_of.get(p.$b);
    if (ur !== undefined) {
      if (len > 0 && byte !== 0) {
        if (ur.msg !== undefined) {
          // Allow constructing a non-empty raw slice over an unprojected/misaligned pointer so
          // untyped `swap_nonoverlapping` can read `.len` before scaling back to raw bytes.
          return { $b: p.$b, $o: p.$o, $l: len };
        }
        throw __rt.abort_error(new Error(
          ur.origScale !== undefined
            ? "mires: this pointer is a byte view of " + ur.origScale +
                "-byte elements, not of " + ur.size + "-byte ones"
            : "mires: this pointer is not a byte view of " + ur.size +
                "-byte elements, so it cannot be cast back to one",
        ));
      }
      return { $b: p.$b, $o: p.$o, $l: len };
    }
  }
  if (globalThis.__rt._region_of !== null && isByte && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const rBlk = globalThis.__rt._blk_get(p.$b);
    if (rBlk !== undefined && rBlk.regions !== undefined && (p.$b === rBlk.raw || (rBlk.typed === undefined && rBlk.es === 1))) {
      const rb = globalThis.__rt._region_byte(rBlk, p.$o, len, len > 0);
      if (rb !== undefined) {
        const s = { $b: rb.buf, $o: p.$o - rb.byteBase, $l: len };
        return byte === -1 && globalThis.__rt._bv !== null && globalThis.__rt._bv.sign_slice !== undefined
          ? globalThis.__rt._bv.sign_slice(s)
          : s;
      }
    }
  }
  if (isByte && globalThis.__rt._bv !== null && (p.$es !== undefined || (_has_views && typeof p.$b === "object" && p.$b !== null && p.$b[globalThis.__rt._view_sym] !== undefined))) {
    return globalThis.__rt._bv.slice(p, len, byte);
  }
  if (
    p.$b !== null &&
    typeof p.$b === "object" &&
    (typeof p.$o === "string" || p.$f === 1 || p.$bo !== undefined)
  ) {
    if (
      p.$o === "$v" &&
      p.$b.$v === undefined &&
      Object.prototype.hasOwnProperty.call(p.$b, "$rc") &&
      p.$b.$tp !== undefined
    ) {
      return { $b: p.$b.$tp, $o: 0, $l: len };
    }
    const out = { $b: globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps), $o: 0, $l: len };
    if (p.$es !== undefined) out.$es = p.$es;
    if (p.$pr !== undefined) {
      out.$pr = p.$pr;
      if (p.$ps !== undefined) out.$ps = p.$ps;
    }
    return out;
  }
  if (p.$es !== undefined || p.$pr !== undefined || p.$w !== undefined) {
    const out = { $b: p.$b, $o: p.$o, $l: len };
    if (p.$es !== undefined) out.$es = p.$es;
    if (p.$w !== undefined) out.$w = p.$w;
    if (p.$pr !== undefined) {
      out.$pr = p.$pr;
      if (p.$ps !== undefined) out.$ps = p.$ps;
    }
    return out;
  }
  return { $b: p.$b, $o: p.$o, $l: len };
}

// Tiny V8-inlinable fast path for `slice_from_parts` when wide byte views and scaled pointers are
// statically absent: TurboFan inlines this and can escape-analyze the returned slice record.
globalThis.__rt.sfp = (p, len) =>
  p &&
    typeof p.$b === "object" &&
    p.$b !== null &&
    typeof p.$o === "number" &&
    p.$s === undefined &&
    p.$w === undefined &&
    p.$f === undefined &&
    p.$bo === undefined &&
    !p.$es &&
    !p.$pr &&
    (!_has_views || p.$b[globalThis.__rt._view_sym] === undefined)
    ? { $b: p.$b, $o: p.$o, $l: len }
    : globalThis.__rt.slice_from_parts(p, len);

// A u8/i8 slice reference establishes initialized byte storage. Word reads must
// alias these bytes. Raw slices and MaybeUninit slices do not establish this fact.
globalThis.__rt.byte_slice_ref = (p, signed) => {
  const b = p.$b;
  if (globalThis.__rt._bv === null) {
    if (b !== null && typeof b === "object") {
      const block = globalThis.__rt._blk_get(b);
      if (block !== undefined && block.es === 1 && block.fresh) block.fresh = false;
    }
    return p;
  }
  if (
    p.$s === undefined &&
    typeof b === "object" && b !== null &&
    (!_has_views || b[globalThis.__rt._view_sym] === undefined) &&
    b[globalThis.__rt._freed] !== true
  ) {
    const block = globalThis.__rt._blk_get(b);
    if (block === undefined) return p;
    if (block.typed === undefined || block.typed === b) {
      if (block.es === 1 && block.fresh) block.fresh = false;
      return p;
    }
  }
  return globalThis.__rt._bv.byte_slice_ref(p, !!signed);
};

