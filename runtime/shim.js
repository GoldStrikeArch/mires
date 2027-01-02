// Keep the sources loadable as a classic script for VM tests. The Rust
// emitter indexes these assignments and generates module exports as needed.

globalThis.__rt = {
  js_log_i32: (x) => console.log(x),
  // i64/u64/i128 arrive as BigInt; `toString` prints them bare, without the
  // trailing `n` that logging a BigInt would add.
  js_log_i64: (x) => console.log(x.toString()),
  js_log_f64: (x) => console.log(x),
  js_log_bool: (x) => console.log(x),
  js_log_str: (s) => console.log(s),
  js_abort: (msg) => {
    const ukey = Symbol.for("mires.unwind-state.v1");
    if (globalThis[ukey]) globalThis[ukey].d = 0;
    throw __rt.abort_error(new Error("rust abort: " + msg));
  },
};

// Compiler aborts retain ordinary Error identity and shape. Keep their identities
// outside the error itself so checking an arbitrary host value never reads it.
// Independently extracted runtimes in one realm use the same weak registry.
globalThis.__rt._abort_errors = () => {
  const key = Symbol.for("mires.abort-errors.v1");
  return globalThis[key] || (globalThis[key] = new WeakSet());
};

globalThis.__rt.abort_error = (error) => {
  const pkey = Symbol.for("mires.panic-errors.v1");
  const panics = globalThis[pkey];
  if (panics && panics.has(error)) {
    return error;
  }
  if (error === null || (typeof error !== "object" && typeof error !== "function")) {
    error = new Error(String(error));
  }
  __rt._abort_errors().add(error);
  return error;
};

globalThis.__rt.is_abort = (error) => {
  if (error !== null && typeof error === "object") {
    try {
      if (error instanceof RangeError && Object.getPrototypeOf(error) === RangeError.prototype) {
        const d = Object.getOwnPropertyDescriptor(error, "message");
        const m = d !== undefined && Object.prototype.hasOwnProperty.call(d, "value") ? d.value : undefined;
        if (
          m === "Maximum call stack size exceeded" ||
          m === "Maximum call stack size exceeded." ||
          m === "too much recursion"
        ) {
          return true;
        }
      }
    } catch (ex) {
      if (ex instanceof RangeError) return true;
    }
  }
  return __rt._abort_errors().has(error);
};

// ---------------------------------------------------------------------------
// Numerics (S1-M2). Append below, do not reorder.
//
// Helpers the backend emits calls to for operations that have no short inline
// JavaScript spelling. They are not foreign items, so they live outside the
// object literal above; the naming rule is the same, `__rt.<name>(...)`.
// ---------------------------------------------------------------------------

// A float to integer cast, which Rust defines as saturating: an input past the
// destination's range clamps to its end, and NaN becomes zero. `min` and `max`
// are the destination type's bounds, passed as literals by the backend.
//
// The clamp comes before the truncation, so `Infinity` and huge finite values
// both land on `max` instead of reaching the bitwise operators as NaN.
globalThis.__rt.f2i = (x, min, max) => {
  if (Number.isNaN(x)) return 0;
  if (x <= min) return min;
  if (x >= max) return max;
  // `Math.trunc(-0.5)` is `-0`, and an integer lane must never hold JavaScript's
  // negative zero (`String(-0)` is "-0"); adding zero normalizes it to `+0`.
  return Math.trunc(x) + 0;
};

// The same cast for a BigInt destination: `bits` wide, `signed` or not. The
// bounds are computed here rather than passed in, because they do not fit a
// JS number and so cannot be literals in the argument list.
globalThis.__rt.f2i_big = (x, bits, signed) => {
  if (Number.isNaN(x)) return BigInt("0");
  const width = BigInt(bits);
  const min = signed ? -(BigInt("1") << (width - BigInt("1"))) : BigInt("0");
  const max = signed
    ? (BigInt("1") << (width - BigInt("1"))) - BigInt("1")
    : (BigInt("1") << width) - BigInt("1");
  // Compare in floats: `BigInt(x)` throws on a non-integral or infinite `x`.
  if (x <= Number(min)) return min;
  if (x >= Number(max)) return max;
  return BigInt(Math.trunc(x));
};

// ---------------------------------------------------------------------------
// Fat pointers (S1-M4). Append below, do not reorder.
//
// `&[T]`/`&mut [T]` are `{ buf, off, len }` and `&dyn Trait` is `{ ptr, meta }`,
// both built inline by the backend; nothing here is needed for them. What is
// needed is a write through a reference to an aggregate.
// ---------------------------------------------------------------------------

// Safe property write on Rust objects: `"__proto__"` defines an own data
// property rather than mutating the object's prototype chain.
globalThis.__rt._set_prop = (obj, k, v) => {
  if (k === "__proto__") {
    Object.defineProperty(obj, "__proto__", {
      value: v,
      writable: true,
      enumerable: true,
      configurable: true,
    });
  } else {
    obj[k] = v;
  }
};

// `*target = value` where the pointee is an aggregate: every alias has to see
// the new contents, so the object is overwritten in place rather than rebound.
//
// `Object.assign` alone is wrong for an enum: assigning a variant with fewer
// fields over one with more leaves the old payload keys beside the new `TAG`,
// and a later read of the *new* variant's field would find a stale value. So
// the old keys go first. An array (a tuple, an array, a closure environment)
// truncates instead, since `delete` cannot remove its `length`.
globalThis.__rt.overwrite = (target, value, tagKey) => {
  if (target === value) return target;
  if (target instanceof Map) {
    target.clear();
    if (value instanceof Map) {
      for (const [k, v] of value) target.set(k, v);
    }
    return target;
  }
  if (target instanceof Set) {
    target.clear();
    if (value instanceof Set) {
      for (const v of value) target.add(v);
    }
    return target;
  }
  if (ArrayBuffer.isView(target)) {
    target.set(value);
    return target;
  }
  if (Array.isArray(target)) {
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(target);
      if (ev !== undefined) {
        if (ev.set !== undefined) {
          ev.set(value);
        } else {
          for (let i = 0; i < ev.n; i++) ev.buf[ev.off + i] = value[i];
        }
        return target;
      }
    }
    const n = value.length;
    const old = target.length;
    if (old > n) {
      for (let i = n; i < old; i++) _detach_child(target, target[i], i);
      target.length = n;
    }
    const common = old < n ? old : n;
    for (let i = 0; i < common; i++) {
      const nv = value[i];
      if (!_overwrite_child(target, target[i], nv, i, false)) {
        _detach_child(target, target[i], i);
        _detach_child(value, nv, i);
        target[i] = nv;
      }
    }
    for (let i = common; i < n; i++) {
      const nv = value[i];
      _detach_child(value, nv, i);
      target.push(nv);
    }
    return target;
  }
  const hasOwn = Object.prototype.hasOwnProperty;
  const tk = tagKey !== undefined ? tagKey : "TAG";
  let tagChanged =
    hasOwn.call(target, tk) && hasOwn.call(value, tk) && target[tk] !== value[tk];
  for (const key in target) {
    if (hasOwn.call(target, key) && !hasOwn.call(value, key)) {
      tagChanged = true;
      _detach_child(target, target[key], key);
      delete target[key];
    }
  }
  if (!tagChanged) {
    for (const key in value) {
      if (hasOwn.call(value, key) && !hasOwn.call(target, key)) {
        tagChanged = true;
        break;
      }
    }
  }
  for (const key in value) {
    if (!hasOwn.call(value, key)) continue;
    const nv = value[key];
    const ov = hasOwn.call(target, key) ? target[key] : undefined;
    if (!_overwrite_child(target, ov, nv, key, tagChanged)) {
      _detach_child(target, ov, key);
      _detach_child(value, nv, key);
      if (key === "__proto__") {
        globalThis.__rt._set_prop(target, key, nv);
      } else {
        target[key] = nv;
      }
    }
  }
  return target;
};
function _detach_child(owner, child, key) {
  if (globalThis.__rt._boxes !== null && child !== null && typeof child === "object") {
    const slot = globalThis.__rt._boxes.peek_child(child);
    if (slot !== undefined && slot.$b === owner && slot.$o === key) {
      globalThis.__rt._boxes.delete(child);
    }
  }
}
function _can_overwrite_child(oldChild, newChild) {
  if (
    oldChild instanceof Map ||
    oldChild instanceof Set ||
    newChild instanceof Map ||
    newChild instanceof Set
  ) {
    return false;
  }
  const oldView = ArrayBuffer.isView(oldChild);
  const newView = ArrayBuffer.isView(newChild);
  if (oldView || newView) {
    return (
      oldView &&
      newView &&
      !(oldChild instanceof DataView) &&
      !(newChild instanceof DataView) &&
      oldChild.constructor === newChild.constructor &&
      oldChild.length === newChild.length
    );
  }
  const oldArr = Array.isArray(oldChild);
  const newArr = Array.isArray(newChild);
  if (oldArr || newArr) {
    if (!oldArr || !newArr) return false;
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(oldChild);
      if (ev !== undefined) return ev.n === newChild.length;
    }
    return oldChild.length === newChild.length;
  }
  const hasOwn = Object.prototype.hasOwnProperty;
  if (
    (hasOwn.call(oldChild, "$b") && hasOwn.call(oldChild, "$o")) ||
    (hasOwn.call(newChild, "$b") && hasOwn.call(newChild, "$o")) ||
    (hasOwn.call(oldChild, "$p") && hasOwn.call(oldChild, "$m")) ||
    (hasOwn.call(newChild, "$p") && hasOwn.call(newChild, "$m"))
  ) {
    return false;
  }
  const oldProto = Object.getPrototypeOf(oldChild);
  const newProto = Object.getPrototypeOf(newChild);
  return (
    (oldProto === null || Object.getPrototypeOf(oldProto) === null) &&
    (newProto === null || Object.getPrototypeOf(newProto) === null)
  );
}
function _overwrite_child(target, oldChild, newChild, key, tagChanged) {
  if (
    !tagChanged &&
    globalThis.__rt._boxes !== null &&
    oldChild !== newChild &&
    oldChild !== null &&
    newChild !== null &&
    typeof oldChild === "object" &&
    typeof newChild === "object"
  ) {
    const slot = globalThis.__rt._boxes.peek_child(oldChild);
    if (
      slot !== undefined &&
      slot.$b === target &&
      slot.$o === key &&
      _can_overwrite_child(oldChild, newChild)
    ) {
      globalThis.__rt.overwrite(oldChild, newChild);
      return true;
    }
  }
  return false;
}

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

// Compile-time knob folded to `false` by `mires-runtime` when whole-program
// analysis proves no `{ ..., $w: ... }` array window slot can be constructed.
globalThis.__rt._has_w = true;
// Compile-time knob folded to `false` by `mires-runtime` when whole-program
// analysis proves every `write_bytes` call is 1-byte (`zero === undefined`).
globalThis.__rt._wb_has_agg = true;
globalThis.__rt._untyped_raw_sym = Symbol("mires.untyped_raw");

// offset_from(a, b): how many elements `a` is past `b`, for an *aggregate*
// pointee. The thin case is `a.off - b.off` and the backend emits it inline;
// this exists for the one shape that subtraction cannot answer.
//
// A reference to an aggregate is the object itself, so a raw pointer made from
// one that arrived as a value -- a parameter, the result of a call -- is a
// `__rt.box`: a buffer of one holding the object, which knows the object but
// not where it lives. When the two records name different buffers, exactly one
// of them can be that box, and the place it is asking about is where its object
// sits in the *other* buffer. Identity finds it: an aggregate is one JavaScript
// object, and it is in a buffer at most once.
globalThis.__rt.offset_from = (a, b, es) => {
  if (a === b) return 0;
  if (
    a !== null && b !== null && typeof a === "object" && typeof b === "object" &&
    a.$b !== undefined && a.$b === b.$b &&
    typeof a.$o === "number" && typeof b.$o === "number" &&
    a.$pr === undefined && b.$pr === undefined &&
    a.$w === undefined && b.$w === undefined &&
    a.$s === undefined && b.$s === undefined &&
    a.$es === undefined && b.$es === undefined &&
    a.$bo === undefined && b.$bo === undefined
  ) {
    return a.$o === b.$o ? 0 : a.$o - b.$o;
  }
  if (typeof a === "number" && globalThis.__rt._live_addrs !== null && a >= 4096) {
    a = globalThis.__rt.resolve_addr(a);
  }
  if (typeof b === "number" && globalThis.__rt._live_addrs !== null && b >= 4096) {
    b = globalThis.__rt.resolve_addr(b);
  }
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    if (typeof a !== "number" && typeof b === "number" && (b | 0) < 0) {
      const ra = globalThis.__rt._w2.recover_addr(a);
      if (ra !== 0) a = ra;
    } else if (typeof b !== "number" && typeof a === "number" && (a | 0) < 0) {
      const rb = globalThis.__rt._w2.recover_addr(b);
      if (rb !== 0) b = rb;
    }
  }
  if (typeof a === "number" || typeof b === "number") {
    return es > 1 ? Math.trunc((a - b) / es) : a - b;
  }
  if (a === null || b === null || (a === undefined && b === undefined)) return 0;
  while (a !== null && typeof a === "object" && a.$pr !== undefined && a.$ps === undefined) a = a.$pr;
  while (b !== null && typeof b === "object" && b.$pr !== undefined && b.$ps === undefined) b = b.$pr;
  if (
    a.$b === b.$b &&
    typeof a.$o === "number" && typeof b.$o === "number" &&
    a.$pr === undefined && b.$pr === undefined &&
    a.$w === undefined && b.$w === undefined &&
    a.$s === undefined && b.$s === undefined &&
    a.$es === undefined && b.$es === undefined &&
    a.$bo === undefined && b.$bo === undefined
  ) {
    return a.$o === b.$o ? 0 : a.$o - b.$o;
  }
  const unwrap = (p, hintEs) => {
    if (p.$pr !== undefined) {
      const base = unwrap(p.$pr, p.$ps !== undefined ? p.$ps : hintEs);
      const baseOff = base.inB ? base.off : base.off * base.elemEs;
      const extra = p.$s !== undefined && typeof p.$o === "number" ? p.$o : 0;
      return { buf: base.buf, off: baseOff + extra, w: 1, inB: true, elemEs: base.elemEs };
    }
    if (p.$b === undefined && !("$b" in p)) {
      return {
        buf: p,
        off: 0,
        w: 1,
        inB: true,
        elemEs: hintEs !== undefined ? hintEs : (es > 0 ? es : 1),
      };
    }
    let w = p.$w !== undefined ? p.$w : 1;
    let buf = p.$b;
    let off = p.$o;
    let inB = p.$s !== undefined;
    let elemEs = p.$s !== undefined
      ? p.$s
      : (p.$es !== undefined
          ? (w > 1 ? p.$es / w : p.$es)
          : (hintEs !== undefined
              ? (w > 1 ? hintEs / w : hintEs)
              : (es > 0 ? (w > 1 ? es / w : es) : 1)));
    if (p.$bo !== undefined) {
      off = p.$bo;
      w = 1;
      inB = true;
      if (p.$ps !== undefined) elemEs = p.$ps;
    }
    for (let depth = 0; depth < 16 && buf !== null && typeof buf === "object"; depth++) {
      if (globalThis.__rt._bv !== null) {
        const bv = globalThis.__rt._bv.get_bv(buf);
        if (bv !== undefined) {
          if (bv.pr !== undefined) {
            const base = unwrap(bv.pr, bv.ps);
            const baseOff = base.inB ? base.off : base.off * base.elemEs;
            return { buf: base.buf, off: baseOff + (typeof off === "number" ? off : 0), w: 1, inB: true, elemEs: base.elemEs };
          }
          off = (typeof off === "number" ? off : 0) + (bv.bo !== undefined ? bv.bo : 0);
          inB = true;
          w = 1;
          elemEs = bv.size;
          buf = bv.buf;
          continue;
        }
      }
      if (globalThis.__rt._chunk_view_of !== null) {
        const cv = globalThis.__rt._chunk_view_of.get(buf);
        if (cv !== undefined) {
          const cvEs = cv.es !== undefined ? cv.es : (cv.width > 0 ? elemEs / cv.width : elemEs);
          if (inB) {
            off = off + cv.off * cvEs;
          } else {
            off = cv.off + off * cv.width;
            w *= cv.width;
          }
          elemEs = cvEs;
          buf = cv.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_unelem_of !== null) {
        const pub = globalThis.__rt._pod_unelem_of.get(buf);
        if (pub !== undefined) {
          const subEs = pub.count > 0 ? elemEs / pub.count : elemEs;
          if (inB) {
            off = off + pub.off * subEs;
          } else {
            off = pub.off + off * pub.count;
            w *= pub.count;
          }
          elemEs = subEs;
          buf = pub.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_elem_view_of !== null) {
        const pev = globalThis.__rt._pod_elem_view_of.get(buf);
        if (pev !== undefined) {
          if (pev.bo !== undefined) {
            off = (inB ? off : off * elemEs) + pev.bo;
            inB = true;
            w = 1;
            elemEs = pev.ps !== undefined ? pev.ps : elemEs * pev.count;
            buf = pev.buf;
            continue;
          }
          if (pev.key === undefined) {
            if (!inB) {
              off = off * elemEs;
              inB = true;
              w = 1;
            }
            elemEs = elemEs * pev.count;
            buf = pev.buf;
            continue;
          }
        }
      }
      if (globalThis.__rt._flatten_view_of !== null) {
        const fv = globalThis.__rt._flatten_view_of.get(buf);
        if (fv !== undefined) {
          if (!inB) {
            off = off * elemEs;
            inB = true;
            w = 1;
          }
          elemEs = elemEs * fv.n;
          buf = fv.buf;
          continue;
        }
      }
      if (globalThis.__rt._field_view_of !== null) {
        const fvo = globalThis.__rt._field_view_of.get(buf);
        if (fvo !== undefined) {
          if (fvo.bo !== undefined) {
            const step = inB ? 1 : elemEs;
            off = (typeof off === "number" ? off * step : 0) + fvo.bo;
            inB = true;
            w = 1;
            elemEs = fvo.ps !== undefined ? fvo.ps : 1;
            buf = fvo.obj;
            continue;
          }
          if (fvo.f && Object.prototype.hasOwnProperty.call(fvo.obj, fvo.key)) {
            const held = fvo.obj[fvo.key];
            if (held !== null && typeof held === "object") {
              buf = held;
              off = typeof off === "number" ? off : 0;
              continue;
            }
          }
          buf = fvo.obj;
          off = fvo.key;
          break;
        }
      }
      if (globalThis.__rt._scalar_view_of !== null) {
        const sv = globalThis.__rt._scalar_view_of.get(buf);
        if (sv !== undefined) {
          off = (inB ? off : off * sv.size) + sv.phase;
          inB = true;
          w = 1;
          elemEs = 1;
          buf = sv.buf;
          continue;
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
          off = ub.off + (inB ? off : off * ub.size);
          inB = true;
          w = 1;
          elemEs = 1;
          buf = ub.buf;
          continue;
        }
      }
      if (globalThis.__rt._sign_view_of !== null) {
        const sgn = globalThis.__rt._sign_view_of.get(buf);
        if (sgn !== undefined) {
          buf = sgn;
          continue;
        }
      }
      if (globalThis.__rt._unscale_refuse_of !== null) {
        const ur = globalThis.__rt._unscale_refuse_of.get(buf);
        if (ur !== undefined) {
          off = ur.off + (inB ? off : off * ur.size);
          inB = true;
          w = 1;
          elemEs = ur.origScale !== undefined && !ur.isBv ? ur.origScale : 1;
          buf = ur.buf;
          continue;
        }
      }
      if (globalThis.__rt._element_view_of !== null) {
        const ev = globalThis.__rt._element_view_of.get(buf);
        if (ev !== undefined) {
          const evEs = ev.es !== undefined ? ev.es : elemEs;
          off = inB ? ev.off * evEs + off : ev.off + off;
          elemEs = evEs;
          buf = ev.buf;
          continue;
        }
        if (w === 1 && globalThis.__rt._boxed.has(buf)) {
          const held = buf[0];
          if (held !== null && typeof held === "object") {
            const bev = globalThis.__rt._element_view_of.get(held);
            if (bev !== undefined) {
              const evEs = bev.es !== undefined ? bev.es : elemEs;
              off = inB ? bev.off * evEs + off : bev.off + off * bev.n;
              if (!inB) w = bev.n;
              elemEs = evEs;
              buf = bev.buf;
              continue;
            }
          }
        }
      }
      break;
    }
    return { buf, off, w, inB, elemEs };
  };
  const climbBoxes = (u) => {
    if (globalThis.__rt._boxes === null) return u;
    let cur = u;
    for (let depth = 0; depth < 16 && cur.buf !== null && typeof cur.buf === "object"; depth++) {
      const slot = globalThis.__rt._boxes.get(cur.buf);
      if (slot === undefined || slot.$b === undefined || slot.$b === cur.buf) break;
      if (slot.$f === 1 && slot.$bo !== undefined) {
        cur = {
          buf: slot.$b,
          off: (cur.inB ? cur.off : cur.off * cur.elemEs) + slot.$bo,
          w: 1,
          inB: true,
          elemEs: slot.$ps !== undefined ? slot.$ps : 1,
        };
        continue;
      }
      if (typeof slot.$o === "number" && slot.$s !== undefined) {
        cur = {
          buf: slot.$b,
          off: (cur.inB ? cur.off : cur.off * cur.elemEs) + slot.$o,
          w: 1,
          inB: true,
          elemEs: slot.$s,
        };
        continue;
      }
      if (
        typeof slot.$o === "number" &&
        slot.$s === undefined &&
        !(_has_boxed && globalThis.__rt._boxed.has(slot.$b))
      ) {
        const blk = globalThis.__rt._blk_get(slot.$b);
        const step = slot.$es !== undefined ? slot.$es : (blk !== undefined ? blk.es : undefined);
        if (step !== undefined) {
          cur = {
            buf: slot.$b,
            off: (cur.inB ? cur.off : cur.off * cur.elemEs) + slot.$o * step,
            w: 1,
            inB: true,
            elemEs: step,
          };
          continue;
        }
      }
      break;
    }
    return cur;
  };
  let ua = unwrap(a);
  let ub = unwrap(b);
  if (globalThis.__rt._nv_alias_of !== null) {
    let next;
    if (typeof ua.buf === "object" && ua.buf !== null) {
      while ((next = globalThis.__rt._nv_alias_of.get(ua.buf)) !== undefined) ua.buf = next;
    }
    if (typeof ub.buf === "object" && ub.buf !== null) {
      while ((next = globalThis.__rt._nv_alias_of.get(ub.buf)) !== undefined) ub.buf = next;
    }
  }
  if (ua.buf !== ub.buf) {
    const ca = climbBoxes(ua);
    const cb = climbBoxes(ub);
    if (ca.buf === cb.buf) {
      ua = ca;
      ub = cb;
    } else if (
      ((_has_boxed && globalThis.__rt._boxed.has(ca.buf)) ||
        (Array.isArray(ca.buf) && ca.buf.length === 1 && ca.off === 0)) &&
      ca.buf[0] === cb.buf && cb.buf !== null && typeof cb.buf === "object" && cb.inB
    ) {
      ua = { buf: cb.buf, off: ca.inB ? ca.off : ca.off * ca.elemEs, w: 1, inB: true, elemEs: ca.elemEs };
      ub = cb;
    } else if (
      ((_has_boxed && globalThis.__rt._boxed.has(cb.buf)) ||
        (Array.isArray(cb.buf) && cb.buf.length === 1 && cb.off === 0)) &&
      cb.buf[0] === ca.buf && ca.buf !== null && typeof ca.buf === "object" && ca.inB
    ) {
      ua = ca;
      ub = { buf: ca.buf, off: cb.inB ? cb.off : cb.off * cb.elemEs, w: 1, inB: true, elemEs: cb.elemEs };
    }
  }
  if (ua.buf !== ub.buf) {
    let aHeld = a.$w === undefined && globalThis.__rt._boxed.has(a.$b) ? a.$b[0] : undefined;
    let bHeld = b.$w === undefined && globalThis.__rt._boxed.has(b.$b) ? b.$b[0] : undefined;
    if (globalThis.__rt._nv_alias_of !== null) {
      let next;
      if (typeof aHeld === "object" && aHeld !== null) {
        while ((next = globalThis.__rt._nv_alias_of.get(aHeld)) !== undefined) aHeld = next;
      }
      if (typeof bHeld === "object" && bHeld !== null) {
        while ((next = globalThis.__rt._nv_alias_of.get(bHeld)) !== undefined) bHeld = next;
      }
    }
    if (aHeld === ub.buf && (Array.isArray(ub.buf) || ArrayBuffer.isView(ub.buf))) {
      ua = { buf: ub.buf, off: a.$o * ub.buf.length, w: ub.w, inB: false, elemEs: ub.elemEs };
    } else if (bHeld === ua.buf && (Array.isArray(ua.buf) || ArrayBuffer.isView(ua.buf))) {
      ub = { buf: ua.buf, off: b.$o * ua.buf.length, w: ua.w, inB: false, elemEs: ua.elemEs };
    } else if (
      ((_has_boxed && globalThis.__rt._boxed.has(ua.buf)) ||
        (Array.isArray(ua.buf) && ua.buf.length === 1 && ua.off === 0)) &&
      ua.buf[0] === ub.buf && ub.buf !== null && typeof ub.buf === "object" && ub.inB
    ) {
      ua = { buf: ub.buf, off: ua.inB ? ua.off : ua.off * ua.elemEs, w: 1, inB: true, elemEs: ua.elemEs };
    } else if (
      ((_has_boxed && globalThis.__rt._boxed.has(ub.buf)) ||
        (Array.isArray(ub.buf) && ub.buf.length === 1 && ub.off === 0)) &&
      ub.buf[0] === ua.buf && ua.buf !== null && typeof ua.buf === "object" && ua.inB
    ) {
      ub = { buf: ua.buf, off: ub.inB ? ub.off : ub.off * ub.elemEs, w: 1, inB: true, elemEs: ub.elemEs };
    }
  }
  if (ua.buf === ub.buf) {
    if (ua.off === ub.off && ua.inB === ub.inB) return 0;
    if (ua.inB || ub.inB || (es > 0 && (ua.elemEs !== es || ub.elemEs !== es))) {
      const aB = ua.inB ? ua.off : ua.off * ua.elemEs;
      const bB = ub.inB ? ub.off : ub.off * ub.elemEs;
      return es > 1 ? Math.trunc((aB - bB) / es) : aB - bB;
    }
    const w = ua.w > 1 ? ua.w : ub.w;
    return w > 1 ? Math.trunc((ua.off - ub.off) / w) : ua.off - ub.off;
  }
  const home = (p, other) => {
    if (!globalThis.__rt._boxed.has(p.buf) || !(Array.isArray(other.buf) || ArrayBuffer.isView(other.buf))) return -1;
    return other.buf.indexOf(p.buf[p.off]);
  };
  const inb = home(ua, ub);
  if (inb >= 0) return inb - ub.off;
  const ina = home(ub, ua);
  if (ina >= 0) return ua.off - ina;
  if (!globalThis.__rt._boxed.has(a.$b) && !globalThis.__rt._boxed.has(b.$b)) {
    return a.$o - b.$o;
  }
  throw __rt.abort_error(new Error(
    "mires: `offset_from` between pointers into two different buffers",
  ));
};

// `ptr::eq`: whether two pointers name the same place. `===` answers first, so
// two addresses, and two references to one object, cost nothing; anything that
// is not an object can only be equal that way. `len` is deliberately not
// compared, which makes comparing a fat pointer with the thin pointer to its
// start free.
//
// A pointer that is an object is one of two things, and only one of them is a
// slot. A reference to an aggregate IS that aggregate, and two of those are
// usually distinct unless one is an offset-zero subobject of the other.
// Only compare slot fields when a buffer is present. Otherwise two unrelated records
// compare `undefined` against `undefined` three times and every pair of them is
// equal: `Rc::ptr_eq` on two separate allocations answered true, because
// `ptr::addr_eq` casts both to `*const ()` and a cast to a zero sized pointee is
// the reference form of the source.
globalThis.__rt.ptr_eq = (a, b) => {
  if (a === b) return true;
  if (a === null) a = 0;
  else if (a === undefined) a = globalThis.__rt._zst_addr;
  if (b === null) b = 0;
  else if (b === undefined) b = globalThis.__rt._zst_addr;
  if (typeof a === "number") a = a >>> 0;
  if (typeof b === "number") b = b >>> 0;
  if (a === b) return true;
  if (typeof a === "object" && typeof b === "object") {
    const ab = a.$b;
    if (ab === b.$b) {
      if (ab === undefined) {
        if (!("$b" in a) && !("$b" in b)) return _ptr_eq_bare(a, b);
      } else if (
        ab !== null && (typeof ab === "object" || typeof ab === "string") &&
        a.$s === b.$s && a.$w === b.$w && a.$es === b.$es
      ) {
        if (a.$pr === undefined && b.$pr === undefined) {
          if (a.$o === b.$o) return true;
          if (
            a.$bo === undefined && b.$bo === undefined &&
            (typeof ab === "string" || !_has_views || ab[globalThis.__rt._view_sym] === undefined)
          ) {
            if (typeof a.$o !== "number" || typeof b.$o !== "number") return false;
            if (a.$o >= 0 && b.$o >= 0 && a.$o <= ab.length && b.$o <= ab.length) return false;
            let step;
            if (a.$s !== undefined) step = 1;
            else if (a.$es !== undefined) step = a.$es;
            else if (typeof ab === "string") step = 2;
            else if (ArrayBuffer.isView(ab) && ab.BYTES_PER_ELEMENT) step = ab.BYTES_PER_ELEMENT;
            else {
              const blk = globalThis.__rt._blk_get(ab);
              step = blk !== undefined ? blk.es : 1;
            }
            return (Math.imul(a.$o, step) >>> 0) === (Math.imul(b.$o, step) >>> 0);
          }
        }
        if (a.$pr === b.$pr && a.$o === b.$o) return true;
      }
    }
  }
  return _ptr_eq_slow(a, b);
};
function _ptr_eq_bare(a, b) {
  const aWrap =
    (_has_dangling && a.length === 0 && globalThis.__rt._dangling_of.has(a)) ||
    (globalThis.__rt._field_view_of !== null && globalThis.__rt._field_view_of.has(a));
  const bWrap =
    (_has_dangling && b.length === 0 && globalThis.__rt._dangling_of.has(b)) ||
    (globalThis.__rt._field_view_of !== null && globalThis.__rt._field_view_of.has(b));
  if (aWrap || bWrap) {
    return _ptr_eq_slow(aWrap ? { $b: a, $o: 0 } : a, bWrap ? { $b: b, $o: 0 } : b);
  }
  if (globalThis.__rt._boxes !== null) {
    // Erasure exposes a held object. Follow live owned fields only.
    // Rust by-value containment is acyclic, but host objects needn't be.
    const prefixRoot = (value) => {
      let seen;
      for (;;) {
        const slot = globalThis.__rt._boxes.get(value);
        if (slot === undefined || slot.$f !== 1 || slot.$bo !== 0 ||
            slot.$b[slot.$o] !== value) return value;
        if (seen === undefined) seen = new Set();
        if (seen.has(value)) return undefined;
        seen.add(value);
        value = slot.$b;
      }
    };
    const root = prefixRoot(a);
    if (root !== undefined && root === prefixRoot(b)) return true;
  }
  if (globalThis.__rt._element_view_of === null) return false;
  const aEv = globalThis.__rt._element_view_of.get(a);
  const bEv = globalThis.__rt._element_view_of.get(b);
  if (aEv === undefined && bEv === undefined) return false;
  if (aEv !== undefined && bEv !== undefined) {
    return aEv.buf === bEv.buf && aEv.off === bEv.off;
  }
  const ev = aEv !== undefined ? aEv : bEv;
  const other = aEv !== undefined ? b : a;
  return ev.buf === other && ev.off === 0;
}
function _ptr_eq_slow(a, b) {
  if (typeof a === "number" && globalThis.__rt._live_addrs !== null && a >= 4096) {
    a = globalThis.__rt.resolve_addr(a);
  }
  if (typeof b === "number" && globalThis.__rt._live_addrs !== null && b >= 4096) {
    b = globalThis.__rt.resolve_addr(b);
  }
  if (typeof a === "number" && globalThis.__rt._fn_addrs !== null && a >= 4096) {
    a = globalThis.__rt.resolve_fn_addr(a);
  }
  if (typeof b === "number" && globalThis.__rt._fn_addrs !== null && b >= 4096) {
    b = globalThis.__rt.resolve_fn_addr(b);
  }
  if (a === b) return true;
  const aNum = typeof a === "number";
  const bNum = typeof b === "number";
  if ((aNum && bNum) || (!aNum && typeof a !== "object") || (!bNum && typeof b !== "object")) return false;
  if (!aNum) globalThis.__rt._named(a, "ptr_eq");
  if (!bNum) globalThis.__rt._named(b, "ptr_eq");
  if (globalThis.__rt._nv_alias_of !== null) {
    const unwrapAlias = (p) => {
      if (p === null || typeof p !== "object" || !("$b" in p)) return p;
      if (p.$pr !== undefined) {
        const np = unwrapAlias(p.$pr);
        let pb = p.$b, next;
        if (typeof pb === "object" && pb !== null) {
          while ((next = globalThis.__rt._nv_alias_of.get(pb)) !== undefined) pb = next;
        }
        return np === p.$pr && pb === p.$b ? p : Object.assign({}, p, { $b: pb, $pr: np });
      }
      let pb = p.$b, next;
      if (typeof pb !== "object" || pb === null) return p;
      if (
        p.$o === 0 &&
        _has_boxed &&
        Array.isArray(pb) &&
        pb.length === 1 &&
        globalThis.__rt._boxed.has(pb) &&
        pb[0] !== null &&
        typeof pb[0] === "object"
      ) {
        next = globalThis.__rt._nv_alias_of.get(pb[0]);
        if (next !== undefined) pb = next;
      }
      while ((next = globalThis.__rt._nv_alias_of.get(pb)) !== undefined) pb = next;
      return pb === p.$b ? p : Object.assign({}, p, { $b: pb });
    };
    if (!aNum) a = unwrapAlias(a);
    if (!bNum) b = unwrapAlias(b);
  }
  const unwrapSide = (slot) => {
    let outerPs;
    while (slot.$pr !== undefined) {
      if (slot.$ps !== undefined) outerPs = slot.$ps;
      slot = slot.$pr;
    }
    let hasBo = slot.$bo !== undefined;
    let f = !hasBo && slot.$f !== undefined && slot.$s === undefined && slot.$w === undefined;
    let fk = f ? slot.$o : undefined;
    let fOff;
    let b = slot.$b;
    let o = hasBo ? slot.$bo : (typeof slot.$o === "number" ? slot.$o : 0);
    let key = hasBo || typeof slot.$o !== "number" ? slot.$o : undefined;
    let inB = hasBo || slot.$s !== undefined;
    let es = slot.$s !== undefined ? slot.$s : (slot.$es !== undefined ? slot.$es : outerPs);
    let evEs;
    let flat = 1, pev = undefined, pevOff = 0;
    while (typeof b === "object" && b !== null) {
      if (globalThis.__rt._chunk_view_of !== null) {
        const cv = globalThis.__rt._chunk_view_of.get(b);
        if (cv !== undefined) {
          if (inB) {
            const elemEs = cv.es !== undefined ? cv.es : (es !== undefined && cv.width > 0 ? es / cv.width : undefined);
            o = elemEs !== undefined ? o + cv.off * elemEs : o + cv.off;
          } else {
            o = cv.off + o * cv.width;
            if (es !== undefined && cv.width > 0) es = es / cv.width;
            else if (cv.es !== undefined) es = cv.es;
          }
          b = cv.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_elem_view_of !== null) {
        const pv = globalThis.__rt._pod_elem_view_of.get(b);
        if (pv !== undefined) {
          if (!inB && pev === undefined) { pev = pv; pevOff = o; }
          if (pv.bo !== undefined) {
            o = (inB ? o : (es !== undefined ? o * es : o)) + pv.bo;
            inB = true;
            hasBo = true;
            key = pv.key;
          } else if (pv.key !== undefined) {
            key = pv.key;
            o = 0;
          } else {
            flat *= pv.count;
          }
          b = pv.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_unelem_of !== null) {
        const pub = globalThis.__rt._pod_unelem_of.get(b);
        if (pub !== undefined) {
          if (!inB) {
            o = pub.off + o * pub.count;
            if (es !== undefined && pub.count > 0) es = es / pub.count;
          } else {
            const elemEs = es !== undefined && pub.count > 0 ? es / pub.count : undefined;
            o = elemEs !== undefined ? o + pub.off * elemEs : o + pub.off;
          }
          b = pub.buf;
          continue;
        }
      }
      if (globalThis.__rt._flatten_view_of !== null) {
        const fv = globalThis.__rt._flatten_view_of.get(b);
        if (fv !== undefined) {
          flat *= fv.n;
          b = fv.buf;
          continue;
        }
      }
      if (globalThis.__rt._element_view_of !== null) {
        const ev = globalThis.__rt._element_view_of.get(b);
        if (ev !== undefined) {
          const elemEs = ev.es !== undefined ? ev.es : es;
          o = inB && elemEs !== undefined ? o + ev.off * elemEs : o + ev.off;
          if (ev.es !== undefined) evEs = ev.es;
          b = ev.buf;
          continue;
        }
        if (key === undefined && _has_boxed && globalThis.__rt._boxed.has(b)) {
          const held = b[0];
          const bev = held !== null && typeof held === "object"
            ? globalThis.__rt._element_view_of.get(held)
            : undefined;
          if (bev !== undefined) {
            const elemEs = bev.es !== undefined
              ? bev.es
              : (es !== undefined && bev.n > 0 ? es / bev.n : es);
            o = inB && elemEs !== undefined ? o + bev.off * elemEs : bev.off + o * bev.n;
            if (elemEs !== undefined) {
              evEs = elemEs;
              if (!inB) es = elemEs;
            }
            b = bev.buf;
            continue;
          }
        }
      }
      if (globalThis.__rt._field_view_of !== null) {
        const fvo = globalThis.__rt._field_view_of.get(b);
        if (fvo !== undefined) {
          if (fvo.bo !== undefined) {
            o = (inB ? o : o * (es !== undefined ? es : 1)) + fvo.bo;
            inB = true;
            hasBo = true;
            f = false;
            b = fvo.obj;
            key = fvo.key;
            if (fvo.ps !== undefined) es = fvo.ps;
            continue;
          }
          if (fvo.f) {
            f = true;
            fk = fvo.key;
            fOff = inB ? o : o * (es !== undefined ? es : 1);
            o = 0;
            inB = true;
            b = fvo.obj;
            key = fvo.key;
            continue;
          }
          if (inB || o === 0) {
            b = fvo.obj;
            key = fvo.key;
            continue;
          }
        }
      }
      if (globalThis.__rt._pod_view_of !== null) {
        const pv = globalThis.__rt._pod_view_of.get(b);
        if (pv !== undefined) {
          b = pv.buf;
          continue;
        }
      }
      if (globalThis.__rt._pod_unbyte_of !== null) {
        const ub = globalThis.__rt._pod_unbyte_of.get(b);
        if (ub !== undefined) {
          o = ub.off + (inB ? o : o * ub.size);
          inB = true;
          es = 1;
          b = ub.buf;
          continue;
        }
      }
      if (globalThis.__rt._sign_view_of !== null) {
        const sgn = globalThis.__rt._sign_view_of.get(b);
        if (sgn !== undefined) {
          b = sgn;
          continue;
        }
      }
      if (globalThis.__rt._scalar_view_of !== null) {
        const sv = globalThis.__rt._scalar_view_of.get(b);
        if (sv !== undefined) {
          o = (inB ? o : o * sv.size) + sv.phase;
          inB = true;
          es = 1;
          b = sv.buf;
          continue;
        }
      }
      if (globalThis.__rt._bv !== null) {
        const bv = globalThis.__rt._bv.get_bv(b);
        if (bv !== undefined) {
          if (bv.pr !== undefined) {
            const base = unwrapSide(bv.pr);
            const baseEs = base.es !== undefined ? base.es : bv.ps;
            const baseOff = base.inB ? base.o : base.o * baseEs;
            return {
              b: base.b,
              o: baseOff + o,
              key: base.key,
              inB: true,
              hasBo: false,
              es: baseEs,
              evEs: undefined,
              flat: 1,
              f: base.f,
              fk: base.fk,
              fOff: base.f ? o : undefined,
              pev: undefined,
              pevOff: 0,
            };
          }
          if (bv.bo !== undefined) {
            o += bv.bo;
            hasBo = true;
          }
          inB = true;
          es = bv.size;
          if (bv.key !== undefined) key = bv.key;
          b = bv.buf;
          continue;
        }
        if (globalThis.__rt._bv.get_pref !== undefined) {
          const pref = globalThis.__rt._bv.get_pref(b);
          if (pref !== undefined) {
            inB = true;
            es = pref.ps;
            b = pref.buf;
            continue;
          }
        }
      }
      if (globalThis.__rt._unscale_refuse_of !== null) {
        const ur = globalThis.__rt._unscale_refuse_of.get(b);
        if (ur !== undefined) {
          o = ur.off + (inB ? o : o * ur.size);
          inB = true;
          es = ur.origScale !== undefined && !ur.isBv ? ur.origScale : 1;
          b = ur.buf;
          continue;
        }
      }
      if (globalThis.__rt._split_of !== null) {
        const sp = globalThis.__rt._split_of.get(b);
        if (sp !== undefined) {
          o = sp.pad + (inB ? o : o * sp.es);
          inB = true;
          es = 1;
          b = sp.raw;
          continue;
        }
      }
      if (globalThis.__rt._region_of !== null) {
        const reg = globalThis.__rt._region_of.get(b);
        if (reg !== undefined) {
          o = reg.byteBase + (inB ? o : o * reg.es);
          inB = true;
          es = 1;
          b = reg.addrBuf;
          continue;
        }
      }
      const blk = globalThis.__rt._blk_get(b);
      if (blk !== undefined && blk.typed !== undefined && b !== blk.typed && blk.hdr === undefined) {
        inB = true;
        es = blk.es;
        b = blk.typed;
        continue;
      }
      break;
    }
    return { b, o, key, inB, hasBo, es, evEs, flat, f, fk, fOff, pev, pevOff };
  };
  const bareAddr = (u) => {
    const base = typeof u.b === "number" ? u.b : globalThis.__rt._dangling_of.get(u.b);
    if (base === undefined) return undefined;
    if (u.o === 0) return base >>> 0;
    if (u.inB) return (base + u.o) >>> 0;
    if (u.es !== undefined) return (base + u.o * u.es) >>> 0;
    if (ArrayBuffer.isView(u.b) && u.b.BYTES_PER_ELEMENT) return (base + u.o * u.b.BYTES_PER_ELEMENT) >>> 0;
    return undefined;
  };
  if (aNum || bNum) {
    const num = (aNum ? a : b) >>> 0;
    const obj = aNum ? b : a;
    let u;
    if ("$b" in obj) {
      u = unwrapSide(obj);
    } else if (_has_dangling && obj.length === 0 && globalThis.__rt._dangling_of.has(obj)) {
      return (globalThis.__rt._dangling_of.get(obj) >>> 0) === num;
    } else if (globalThis.__rt._field_view_of !== null && globalThis.__rt._field_view_of.has(obj)) {
      u = unwrapSide({ $b: obj, $o: 0 });
    } else {
      return false;
    }
    const ba = bareAddr(u);
    if (ba !== undefined) return ba === num;
    if (u.b !== null && typeof u.b === "object") {
      let ub = u.b;
      let uOff = u.o;
      let uInB = u.inB;
      const flatMul = u.flat;
      if (u.f && Object.prototype.hasOwnProperty.call(ub, u.fk)) {
        const held = ub[u.fk];
        if (held !== null && typeof held === "object") {
          ub = held;
          uOff = u.fOff !== undefined ? u.fOff : 0;
        }
      }
      if (_has_boxed && globalThis.__rt._boxed.has(ub) && ub[0] !== null && typeof ub[0] === "object") {
        ub = ub[0];
      }
      while (typeof ub === "object" && ub !== null && globalThis.__rt._boxes !== null) {
        const slot = globalThis.__rt._boxes.peek(ub);
        if (
          slot === undefined ||
          slot.$b === undefined ||
          slot.$b === ub ||
          (slot.$b[slot.$o] !== ub &&
            !(slot.$o === "$v" &&
              slot.$b.$v === undefined &&
              Object.prototype.hasOwnProperty.call(slot.$b, "$rc"))) ||
          (_has_boxed && globalThis.__rt._boxed.has(slot.$b))
        ) break;
        const blk = globalThis.__rt._blk_get(ub);
        const uStep = uInB ? 1 : (u.es !== undefined ? u.es : (u.evEs !== undefined ? u.evEs : (blk !== undefined ? blk.es : (ArrayBuffer.isView(ub) && ub.BYTES_PER_ELEMENT ? ub.BYTES_PER_ELEMENT : 1))));
        const curBytes = uInB ? uOff : (uOff * uStep) / flatMul;
        if (slot.$bo !== undefined) {
          uOff = curBytes + slot.$bo;
        } else {
          const sBlk = globalThis.__rt._blk_get(slot.$b);
          const sStep = slot.$s !== undefined ? 1 : (sBlk !== undefined ? sBlk.es : (slot.$es !== undefined ? slot.$es : 1));
          uOff = curBytes + (typeof slot.$o === "number" ? slot.$o * sStep : 0);
        }
        uInB = true;
        ub = slot.$b;
      }
      const base = globalThis.__rt._addrs.get(ub);
      if (base !== undefined) {
        const blk = globalThis.__rt._blk_get(ub);
        const effStep = uInB
          ? 1
          : (u.es !== undefined ? u.es : (u.evEs !== undefined ? u.evEs : (blk !== undefined ? blk.es : (ArrayBuffer.isView(ub) && ub.BYTES_PER_ELEMENT ? ub.BYTES_PER_ELEMENT : 1))));
        return ((base + (uInB ? uOff : (uOff * effStep) / flatMul)) >>> 0) === num;
      }
    }
    return false;
  }
  let l = a, r = b;
  const aSlot = "$b" in l;
  const bSlot = "$b" in r;
  if (!aSlot && !bSlot) return _ptr_eq_bare(l, r);
  const resolveBare = (bare, other) => {
    if (_has_dangling && bare.length === 0 && globalThis.__rt._dangling_of.has(bare)) {
      return { $b: bare, $o: 0 };
    }
    if (globalThis.__rt._field_view_of !== null && globalThis.__rt._field_view_of.has(bare)) {
      return { $b: bare, $o: 0 };
    }
    let op = other;
    while (op.$pr !== undefined) op = op.$pr;
    if (op.$s === undefined && op.$w === undefined && op.$b !== null && typeof op.$b === "object" && (op.$f !== undefined || (op.$o === "$v" && Object.prototype.hasOwnProperty.call(op.$b, "$rc"))) && Object.prototype.hasOwnProperty.call(op.$b, op.$o) && op.$b[op.$o] === bare) {
      return true;
    }
    if (
      op.$w === undefined &&
      op.$f === undefined &&
      op.$b === bare &&
      op.$o === 0 &&
      (Array.isArray(bare) || ArrayBuffer.isView(bare))
    ) {
      return true;
    }
    const ev = globalThis.__rt._element_view_of !== null ? globalThis.__rt._element_view_of.get(bare) : undefined;
    if (ev !== undefined) {
      return ev.es !== undefined && ev.es > 1
        ? { $b: ev.buf, $o: ev.off, $es: ev.es }
        : { $b: ev.buf, $o: ev.off };
    }
    if (globalThis.__rt._boxes !== null) {
      const slot = globalThis.__rt._boxes.peek(bare);
      if (
        slot !== undefined &&
        slot.$b !== undefined &&
        (slot.$b[slot.$o] === bare ||
          (slot.$o === "$v" &&
            slot.$b.$v === undefined &&
            Object.prototype.hasOwnProperty.call(slot.$b, "$rc")))
      ) {
        const block = globalThis.__rt._blk_get(slot.$b);
        return block !== undefined && block.es > 1 ? { $b: slot.$b, $o: slot.$o, $es: block.es } : slot;
      }
    }
    // A bare aggregate may have no box at all. Only a known layout offset
    // can identify a projection with its parent: a named slot also defaults
    // to offset zero when the actual field offset is unknown.
    const field = unwrapSide(other);
    return field.hasBo && field.b === bare && (field.o >>> 0) === 0;
  };
  if (!aSlot) {
    const res = resolveBare(l, r);
    if (typeof res === "boolean") return res;
    l = res;
  }
  if (!bSlot) {
    const res = resolveBare(r, l);
    if (typeof res === "boolean") return res;
    r = res;
  }
  const ls = unwrapSide(l);
  const rs = unwrapSide(r);
  const la = bareAddr(ls);
  const ra = bareAddr(rs);
  if (la !== undefined && ra !== undefined) return la === ra;
  if (la !== undefined || ra !== undefined) {
    const bare = la !== undefined ? la : ra;
    const other = la !== undefined ? rs : ls;
    if (other.b !== null && typeof other.b === "object") {
      let ob = other.b;
      if (_has_boxed && globalThis.__rt._boxed.has(ob) && ob[0] !== null && typeof ob[0] === "object") {
        ob = ob[0];
      }
      const base = globalThis.__rt._addrs.get(ob);
      if (base !== undefined) {
        const blk = globalThis.__rt._blk_get(ob);
        const step = other.inB
          ? 1
          : (other.es !== undefined ? other.es : (other.evEs !== undefined ? other.evEs : (blk !== undefined ? blk.es : (ArrayBuffer.isView(ob) && ob.BYTES_PER_ELEMENT ? ob.BYTES_PER_ELEMENT : 1))));
        return ((base + (other.o * step) / other.flat) >>> 0) === bare;
      }
    }
    return false;
  }
  if (ls.b !== rs.b && globalThis.__rt._boxes !== null) {
    if (_has_boxed && typeof ls.b === "object" && ls.b !== null && globalThis.__rt._boxed.has(ls.b) && ls.b[0] !== null && typeof ls.b[0] === "object") {
      ls.b = ls.b[0];
    }
    if (_has_boxed && typeof rs.b === "object" && rs.b !== null && globalThis.__rt._boxed.has(rs.b) && rs.b[0] !== null && typeof rs.b[0] === "object") {
      rs.b = rs.b[0];
    }
    const climbBoxes = (s, target) => {
      while (s.b !== target && typeof s.b === "object" && s.b !== null) {
        const slot = globalThis.__rt._boxes.peek(s.b);
        if (
          slot === undefined ||
          slot.$b === undefined ||
          slot.$b === s.b ||
          (slot.$b[slot.$o] !== s.b &&
            !(slot.$o === "$v" &&
              slot.$b.$v === undefined &&
              Object.prototype.hasOwnProperty.call(slot.$b, "$rc"))) ||
          (_has_boxed && globalThis.__rt._boxed.has(slot.$b))
        ) break;
        const blk = globalThis.__rt._blk_get(s.b);
        const step = s.inB ? 1 : (s.es !== undefined ? s.es : (s.evEs !== undefined ? s.evEs : (blk !== undefined ? blk.es : (ArrayBuffer.isView(s.b) && s.b.BYTES_PER_ELEMENT ? s.b.BYTES_PER_ELEMENT : 1))));
        const curBytes = s.inB ? s.o : (s.o * step) / s.flat;
        if (slot.$bo !== undefined) {
          s.o = curBytes + slot.$bo;
          s.key = slot.$o;
        } else {
          const sBlk = globalThis.__rt._blk_get(slot.$b);
          const sStep = slot.$s !== undefined ? 1 : (sBlk !== undefined ? sBlk.es : (slot.$es !== undefined ? slot.$es : 1));
          s.o = curBytes + (typeof slot.$o === "number" ? slot.$o * sStep : 0);
          s.key = typeof slot.$o === "string" && curBytes === 0 ? slot.$o : undefined;
        }
        s.inB = true;
        s.hasBo = true;
        s.flat = 1;
        s.es = undefined;
        s.evEs = undefined;
        s.b = slot.$b;
      }
    };
    climbBoxes(ls, rs.b);
    climbBoxes(rs, ls.b);
  }
  const lb = ls.b, lo = ls.o, lKey = ls.key, lInB = ls.inB, lHasBo = ls.hasBo, lEs = ls.es, lEvEs = ls.evEs, lFlat = ls.flat, lPev = ls.pev, lPevOff = ls.pevOff;
  const rb = rs.b, ro = rs.o, rKey = rs.key, rInB = rs.inB, rHasBo = rs.hasBo, rEs = rs.es, rEvEs = rs.evEs, rFlat = rs.flat, rPev = rs.pev, rPevOff = rs.pevOff;
  if (lb === rb && typeof lb !== "number" && (lKey === rKey || (lHasBo && rHasBo) || (lHasBo && rKey === undefined) || (rHasBo && lKey === undefined))) {
    if (lKey !== undefined && lKey === rKey) {
      // A matching key names the start of the field, not every element of its view.
      if (lHasBo && !rHasBo && !rInB && ro === 0 && l.$s === undefined) return lPevOff === 0;
      if (rHasBo && !lHasBo && !lInB && lo === 0 && r.$s === undefined) return rPevOff === 0;
    }
    if (lInB && rInB) return (lo >>> 0) === (ro >>> 0);
    if (!lInB && !rInB) return lo * rFlat === ro * lFlat;
    if (lInB) {
      const rBlk = globalThis.__rt._blk_get(rb);
      const baseEs = lEs !== undefined && lEs > 0 ? lEs : lEvEs;
      const rBase = rEs !== undefined && rEs > 0 ? rEs : rEvEs;
      const outerEs = (baseEs !== undefined ? baseEs : (rBlk !== undefined ? rBlk.es : (ArrayBuffer.isView(rb) && rb.BYTES_PER_ELEMENT ? rb.BYTES_PER_ELEMENT : 1))) * lFlat;
      const rStep = rBase !== undefined ? rBase : outerEs / rFlat;
      return (lo >>> 0) === ((ro * rStep) >>> 0);
    }
    const lBlk = globalThis.__rt._blk_get(lb);
    const baseEs = rEs !== undefined && rEs > 0 ? rEs : rEvEs;
    const lBase = lEs !== undefined && lEs > 0 ? lEs : lEvEs;
    const outerEs = (baseEs !== undefined ? baseEs : (lBlk !== undefined ? lBlk.es : (ArrayBuffer.isView(lb) && lb.BYTES_PER_ELEMENT ? lb.BYTES_PER_ELEMENT : 1))) * rFlat;
    const lStep = lBase !== undefined ? lBase : outerEs / lFlat;
    return ((lo * lStep) >>> 0) === (ro >>> 0);
  }
  let lp = l, rp = r;
  while (lp.$pr !== undefined) lp = lp.$pr;
  while (rp.$pr !== undefined) rp = rp.$pr;
  const lFieldDirect = lp.$s === undefined && lp.$w === undefined && lp.$b !== null && typeof lp.$b === "object" && (lp.$f !== undefined || (lp.$o === "$v" && Object.prototype.hasOwnProperty.call(lp.$b, "$rc"))) && (!lInB || (lHasBo && lo === lp.$bo));
  const rFieldDirect = rp.$s === undefined && rp.$w === undefined && rp.$b !== null && typeof rp.$b === "object" && (rp.$f !== undefined || (rp.$o === "$v" && Object.prototype.hasOwnProperty.call(rp.$b, "$rc"))) && (!rInB || (rHasBo && ro === rp.$bo));
  if (lFieldDirect && rKey === undefined && !rInB && ro === 0 && _has_boxed && Object.prototype.hasOwnProperty.call(lp.$b, lp.$o)) {
    const rBoxed = globalThis.__rt._boxed.has(rb) ? rb[0] : (globalThis.__rt._boxed.has(rp.$b) && rb === rp.$b[0] ? rb : undefined);
    if (rBoxed !== undefined && lp.$b[lp.$o] === rBoxed) return true;
  }
  if (rFieldDirect && lKey === undefined && !lInB && lo === 0 && _has_boxed && Object.prototype.hasOwnProperty.call(rp.$b, rp.$o)) {
    const lBoxed = globalThis.__rt._boxed.has(lb) ? lb[0] : (globalThis.__rt._boxed.has(lp.$b) && lb === lp.$b[0] ? lb : undefined);
    if (lBoxed !== undefined && rp.$b[rp.$o] === lBoxed) return true;
  }
  if (globalThis.__rt._pod_elem_view_of !== null && (lPev !== undefined || rPev !== undefined)) {
    if (lPev !== undefined && !rInB && globalThis.__rt._pev_matches_slot(lPev, lPevOff, rb, rKey, ro)) return true;
    if (rPev !== undefined && !lInB && globalThis.__rt._pev_matches_slot(rPev, rPevOff, lb, lKey, lo)) return true;
  }
  return false;
}

// Metadata participates in equality of two pointers to the same unsized type.
globalThis.__rt.slice_ptr_eq = (a, b) =>
  a === b || (a.$l === b.$l && globalThis.__rt.ptr_eq(a, b));
globalThis.__rt.fat_ptr_eq = (a, b) =>
  a === b || (a.$m === b.$m && globalThis.__rt.ptr_eq(a.$p, b.$p));

// `<`, `<=`, `>`, `>=` and `Ord` on two pointers, as -1, 0 or 1. Two slots into
// one buffer compare by offset, which is exact. Anything else falls back to the
// synthetic addresses, which orders by buffer first and by offset within it.
globalThis.__rt.ptr_cmp = (a, b, size) => {
  if (a === b) {
    globalThis.__rt._named(a, "ptr_cmp");
    return 0;
  }
  let aSize = size;
  let bSize = size;
  while (a !== null && typeof a === "object" && a.$pr !== undefined) {
    if (a.$ps !== undefined) aSize = a.$ps;
    a = a.$pr;
  }
  while (b !== null && typeof b === "object" && b.$pr !== undefined) {
    if (b.$ps !== undefined) bSize = b.$ps;
    b = b.$pr;
  }
  if (
    a !== null && b !== null && typeof a === "object" && typeof b === "object" &&
    a.$b !== undefined && a.$b === b.$b && typeof a.$b !== "number" &&
    a.$s === b.$s && a.$es === b.$es && a.$w === b.$w &&
    a.$f === undefined && b.$f === undefined &&
    a.$bo === undefined && b.$bo === undefined &&
    (a.$s !== undefined || a.$es !== undefined || aSize === bSize) &&
    (globalThis.__rt._bv === null || !globalThis.__rt._bv.is_bv(a.$b))
  ) {
    globalThis.__rt._named(a, "ptr_cmp");
    if (a.$o === b.$o) return 0;
    if (typeof a.$o === "number" && typeof b.$o === "number" && a.$o >= 0 && b.$o >= 0) {
      const step = a.$s !== undefined
        ? 1
        : a.$es !== undefined
        ? a.$es
        : (a.$w !== undefined && a.$w > 0 ? aSize / a.$w : aSize);
      if (
        step > 0 &&
        globalThis.__rt._addrNext < 2147483648 &&
        a.$o * step < 2147475456 &&
        b.$o * step < 2147475456 &&
        (!_has_views || a.$b[globalThis.__rt._view_sym] === undefined)
      ) {
        return a.$o < b.$o ? -1 : 1;
      }
    }
  }
  const x = globalThis.__rt.addr(a, aSize, 0) >>> 0;
  const y = globalThis.__rt.addr(b, bSize, 0) >>> 0;
  return x < y ? -1 : x > y ? 1 : 0;
};

// Metadata participates in ordering of two pointers to the same unsized type:
// data addresses compare first, and equal data addresses tie-break by metadata
// (`len` for slices/str, vtable or tail metadata for dyn/unsized-tail pointers).
globalThis.__rt.slice_ptr_cmp = (a, b, size) => {
  const d = globalThis.__rt.ptr_cmp(a, b, size);
  return d !== 0 ? d : a.$l < b.$l ? -1 : a.$l > b.$l ? 1 : 0;
};
globalThis.__rt.fat_ptr_cmp = (a, b, size) => {
  const d = globalThis.__rt.ptr_cmp(a.$p, b.$p, size);
  if (d !== 0) return d;
  if (a.$m === b.$m) return 0;
  const x = globalThis.__rt.addr(a.$m, 1, 0) >>> 0;
  const y = globalThis.__rt.addr(b.$m, 1, 0) >>> 0;
  return x < y ? -1 : x > y ? 1 : 0;
};

// offset(p, count, size): the wrapping offset, `ptr::wrapping_add` and the
// `arith_offset` intrinsic, which is the one offset Rust allows on a pointer
// with no provenance -- so it is the one that has to tell the forms apart. A
// number moves by `count * size` bytes and stays a number; a slot gets a new
// record, because a slot record is immutable; a scaled slot keeps its `sc`, or
// it could never be cast back.
//
// The strict offset (`ptr::add`) is emitted inline by the backend instead: it
// requires the pointer to point into an allocation, so an address cannot reach
// it in a program that is not already undefined behaviour, and keeping it a
// record literal is what lets `p.buf[p.off + 1]` fold out of it.
globalThis.__rt.offset = (p, count, size) => {
  if (typeof p === "number") {
    const u = p >>> 0;
    const next = (u + Math.imul(count, size)) >>> 0;
    if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && (u | 0) < 0) return next;
    return u >= 4096 && globalThis.__rt._live_addrs !== null && next >= 4096
      ? globalThis.__rt.resolve_addr(next, size)
      : next;
  }
  // The reference form of a zero-sized value is the address `_zst_addr` (see
  // `addr`): a zero-sized step leaves it as it is, any other one is arithmetic on
  // that address.
  if (p === undefined) {
    return count === 0 || size === 0 ? p : (globalThis.__rt._zst_addr + Math.imul(count, size)) >>> 0;
  }
  if (p !== null && typeof p === "object" && typeof p.$b === "number" && p.$pr === undefined) {
    const base = p.$s !== undefined
      ? p.$b + p.$o
      : p.$b + Math.imul(p.$o, p.$es !== undefined ? p.$es : size);
    return (base + Math.imul(count, p.$s !== undefined ? 1 : size)) >>> 0;
  }
  if (p.$fp !== undefined) {
    const m = _fp_meta !== null ? _fp_meta.get(p) : undefined;
    const nextBo = p.$bo + Math.imul(count, p.$s !== undefined ? 1 : size);
    if (nextBo === 0) {
      const out = { $b: p.$fp, $o: p.$fk };
      if (m !== undefined) {
        if (m.f) out.$f = 1;
        if (m.bo !== undefined) out.$bo = m.bo;
        if (m.ps !== undefined) out.$ps = m.ps;
      }
      return out;
    }
    return _mk_fp(
      p.$fp,
      p.$fk,
      nextBo,
      p.$s,
      m !== undefined ? m.bo : undefined,
      m !== undefined ? m.ps : undefined,
      m !== undefined ? m.f : false,
    );
  }
  if (
    globalThis.__rt._unscale_refuse_of !== null &&
    p.$b !== null && typeof p.$b === "object" &&
    typeof p.$o === "number" && p.$s === undefined
  ) {
    const ur = globalThis.__rt._unscale_refuse_of.get(p.$b);
    if (ur !== undefined) {
      const noff = ur.off + (p.$o + count) * size;
      if (ur.pv !== undefined && noff === ur.po) return ur.pv;
      if (ur.isBv && globalThis.__rt._bv !== null) {
        const bv = globalThis.__rt._bv.get_bv(ur.buf);
        if (bv !== undefined && bv.key !== undefined && noff === 0) {
          if (bv.pr !== undefined) return { $b: bv.buf, $o: bv.key, $pr: bv.pr, $ps: bv.ps };
          const out = { $b: bv.buf, $o: bv.key };
          if (bv.bo !== undefined) out.$bo = bv.bo;
          if (bv.ps !== undefined) out.$ps = bv.ps;
          return out;
        }
      }
    }
  }
  if (p.$pr !== undefined) {
    if (count === 0) return p;
    if (
      typeof p.$o === "number" &&
      ((globalThis.__rt._pod_elem_view_of !== null && globalThis.__rt._pod_elem_view_of.has(p.$b)) ||
        (p.$ps === undefined && (ArrayBuffer.isView(p.$b) || Array.isArray(p.$b))))
    ) {
      return { $b: p.$b, $o: p.$o + count };
    }
    throw __rt.abort_error(new Error(
      "mires: pointer arithmetic cannot leave a zero-offset aggregate field",
    ));
  }
  if (typeof p.$o === "string" || p.$f === 1 || p.$bo !== undefined) {
    if (count === 0) return p;
    const fv = globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps);
    return size > 1 ? { $b: fv, $o: count, $es: size } : { $b: fv, $o: count };
  }
  if (p.$s === undefined) {
    const moved = p.$es !== undefined
      ? (size === p.$es
          ? { $b: p.$b, $o: p.$o + count, $es: p.$es }
          : { $b: p.$b, $o: Math.imul(p.$o, p.$es) + Math.imul(count, size), $s: p.$es })
      : { $b: p.$b, $o: p.$o + count };
    if (p.$pv !== undefined) {
      moved.$pv = p.$pv;
      moved.$po = p.$po;
    }
    return moved;
  }
  const moved = { $b: p.$b, $o: p.$o + count, $s: p.$s };
  if (p.$pv !== undefined) {
    moved.$pv = p.$pv;
    moved.$po = p.$po;
  }
  return moved;
};

// The element range a run of `count` units at `p` names: the buffer, the index
// of the first element, and how many there are. `op` names the caller, so that
// every refusal below says which operation refused.
//
// For an ordinary slot the count is already in elements. For a scaled slot --
// the byte view an `as *const u8` cast produces -- both the offset and the
// count are in bytes, and only a whole number of elements can be named: an
// offset or a length that is not a multiple of the element size describes bytes
// that this model does not have, and throwing is the honest answer.
//
// The bounds check is not a Rust bounds check (a run past the end of an
// allocation is undefined behaviour, so a program has no right to one); it is
// how a *byte* count over a buffer that does not hold bytes -- the shape a
// missing scale cast would produce -- fails loudly rather than comparing
// `undefined` with `undefined` and reporting equality.
globalThis.__rt._run = (p, count, op) => {
  if (p === null || typeof p !== "object" || p.$b === undefined) {
    throw __rt.abort_error(new Error("mires: `" + op + "` through a pointer that names no buffer"));
  }
  let buf = p.$b;
  let off = p.$o;
  let n = count;
  if (p.$s !== undefined) {
    if (off % p.$s !== 0 || n % p.$s !== 0) {
      throw __rt.abort_error(new Error(
        "mires: `" + op + "` over " + n + " bytes at byte offset " + off +
          " of " + p.$s + "-byte elements",
      ));
    }
    off /= p.$s;
    n /= p.$s;
    if (globalThis.__rt._bv !== null) {
      buf = globalThis.__rt._bv.unwrap_buf(buf);
    }
  }
  if (globalThis.__rt._element_view_of !== null && typeof buf === "object" && buf !== null) {
    const ev = globalThis.__rt._element_view_of.get(buf);
    if (ev !== undefined) {
      buf = ev.buf;
      off += ev.off;
    }
  }
  if (typeof off === "string") {
    if (n > 1) {
      throw __rt.abort_error(new Error(
        "mires: `" + op + "` over " + n + " elements at field `" + off +
          "` reaches past a single field",
      ));
    }
    return { buf: buf, off: off, n: n };
  }
  if (
    (Array.isArray(buf) ||
      ArrayBuffer.isView(buf) ||
      (globalThis.__rt._field_view_of !== null && globalThis.__rt._field_view_of.has(buf))) &&
    off + n > buf.length
  ) {
    throw __rt.abort_error(new Error(
      "mires: `" + op + "` over " + n + " elements at " + off +
        " reaches past the end of a buffer of " + buf.length,
    ));
  }
  return { buf: buf, off: off, n: n };
};

// The scales of two pointers one operation reads together. They have to agree:
// the bytes of a buffer of one element size do not line up with the bytes of a
// buffer of another, and no answer about them would mean anything.
globalThis.__rt._scales = (a, b, op) => {
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") {
    throw __rt.abort_error(new Error("mires: `" + op + "` on a pointer that names no buffer"));
  }
  if (a.$s !== b.$s) {
    throw __rt.abort_error(new Error(
      "mires: `" + op + "` between a pointer of scale " + a.$s +
        " and one of scale " + b.$s,
    ));
  }
};

// copy(dst, src, count): moves `count` elements, correct when the two ranges
// overlap, which is `ptr::copy` and `slice::copy_within`. `clone` is present
// when an element is an aggregate held by value: a byte for byte copy produces
// an independent value, and assigning a JavaScript object would produce an
// alias.
//
// Inside one buffer with nothing to clone, `copyWithin` is the whole operation
// and handles the overlap itself. Otherwise the loop runs away from the
// overlap: upwards when the destination is below the source, downwards when it
// is above. Which store each element gets is `_rebinds`.
// Lazy side map storing opaque object tokens for byte-copied pointer-containing
// aggregates (`ptr::copy_nonoverlapping(&val as *const u8, raw_bytes, size)`).
// `_op` collapses to `null` (pruning `_opaque_copy`, `_opaque_bytes`, `_opaque_prop`)
// whenever no scaled-pointer creator (`scale`, `resolve_addr`, `_bv_enable`) is reachable.
globalThis.__rt._op = 1;
globalThis.__rt._opaque_bytes = null;
globalThis.__rt._opaque_copy = (dst, src, count, effCl, plain) => {
  if (
    dst === null || src === null ||
    typeof dst !== "object" || typeof src !== "object" ||
    dst.$b === undefined || src.$b === undefined ||
    typeof dst.$o !== "number" || typeof src.$o !== "number"
  ) {
    return false;
  }
  const dSc = dst.$s;
  const sSc = src.$s;
  if (sSc !== undefined && dSc === undefined) {
    if (src.$o % sSc !== 0 || count % sSc !== 0) return false;
    const sBuf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(src.$b) : src.$b;
    const dBuf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(dst.$b) : dst.$b;
    const n = count / sSc;
    const sBase = src.$o / sSc;
    if (globalThis.__rt._opaque_bytes === null) globalThis.__rt._opaque_bytes = new WeakMap();
    let dMap = globalThis.__rt._opaque_bytes.get(dBuf);
    if (dMap === undefined) {
      dMap = new Map();
      globalThis.__rt._opaque_bytes.set(dBuf, dMap);
    }
    const each = typeof effCl === "function" ? effCl : null;
    for (let i = 0; i < n; i++) {
      const val = each !== null ? each(sBuf[sBase + i]) : sBuf[sBase + i];
      dMap.set(dst.$o + i * sSc, { val, es: sSc, cl: effCl });
      if (i === 0 && dst.$o === 0 && globalThis.__rt._uninit_owner !== null) {
        const own = globalThis.__rt._uninit_owner.get(dBuf);
        if (own !== undefined && own.size === sSc) {
          if (plain) own.buf[own.off] = val;
          else globalThis.__rt._put(own.buf, own.off, val, globalThis.__rt._blk_get(own.buf) !== undefined);
        }
      }
    }
    const dBlk = globalThis.__rt._blk_get(dBuf);
    if (dBlk !== undefined && dBlk.es === 1 && dBlk.fresh) dBlk.fresh = false;
    return true;
  }
  if (dSc !== undefined && sSc === undefined && globalThis.__rt._opaque_bytes !== null) {
    if (dst.$o % dSc !== 0 || count % dSc !== 0) return false;
    const sBuf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(src.$b) : src.$b;
    const sMap = globalThis.__rt._opaque_bytes.get(sBuf);
    if (sMap === undefined) return false;
    const n = count / dSc;
    for (let i = 0; i < n; i++) {
      const tok = sMap.get(src.$o + i * dSc);
      if (tok === undefined || tok.es !== dSc) return false;
    }
    const dBuf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(dst.$b) : dst.$b;
    const dBase = dst.$o / dSc;
    const put = globalThis.__rt._put;
    const dIsHeap = globalThis.__rt._blk_get(dBuf) !== undefined;
    for (let i = 0; i < n; i++) {
      const tok = sMap.get(src.$o + i * dSc);
      const cl = typeof effCl === "function" ? effCl : (typeof tok.cl === "function" ? tok.cl : null);
      const v = cl !== null ? cl(tok.val) : tok.val;
      if (plain) dBuf[dBase + i] = v;
      else put(dBuf, dBase + i, v, dIsHeap);
    }
    return true;
  }
  return false;
};
globalThis.__rt._opaque_prop = (dBuf, dOff, sBuf, sOff, count) => {
  const sMap = globalThis.__rt._opaque_bytes.get(sBuf);
  if (sMap === undefined || sMap.size === 0) return;
  const moved = [];
  for (const [k, tok] of sMap) {
    if (k >= sOff && k + tok.es <= sOff + count) moved.push([dOff + (k - sOff), tok]);
  }
  if (moved.length === 0) return;
  let dMap = globalThis.__rt._opaque_bytes.get(dBuf);
  if (dMap === undefined) {
    dMap = new Map();
    globalThis.__rt._opaque_bytes.set(dBuf, dMap);
  }
  for (let i = 0; i < moved.length; i++) {
    const at = moved[i][0];
    const tok = moved[i][1];
    dMap.set(at, tok);
    if (at === 0 && globalThis.__rt._uninit_owner !== null) {
      const own = globalThis.__rt._uninit_owner.get(dBuf);
      if (own !== undefined && own.size === tok.es) {
        const v = typeof tok.cl === "function" ? tok.cl(tok.val) : tok.val;
        globalThis.__rt._put(own.buf, own.off, v, globalThis.__rt._blk_get(own.buf) !== undefined);
      }
    }
  }
};

globalThis.__rt.copy = (dst, src, count, clone, plain, es) => {
  if (count === 0) return;
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const dW2 = typeof dst === "number" && (dst | 0) < 0;
    const sW2 = typeof src === "number" && (src | 0) < 0;
    if (dW2 && sW2) {
      const doff = dst & 0x7fffffff;
      const soff = src & 0x7fffffff;
      if (doff !== soff) {
        const bytes = es > 1 ? count * es : count;
        globalThis.__rt._w2.u8.copyWithin(doff, soff, soff + bytes);
      }
      return;
    }
    if (dW2 || sW2) {
      if (es === -1) {
        _w2_copy_bool(globalThis.__rt._w2.u8, dst, src, count, dW2);
        return;
      }
      globalThis.__rt._w2.copy(dst, src, count, clone, plain, es);
      return;
    }
  }
  if (globalThis.__rt._opaque_bytes !== null) {
    globalThis.__rt._copy_slow(dst, src, count, clone, plain, true);
    return;
  }
  if (
    clone === undefined &&
    typeof dst === "object" && dst !== null &&
    typeof src === "object" && src !== null &&
    dst.$s === undefined && src.$s === undefined &&
    dst.$w === undefined && src.$w === undefined
  ) {
    const db = dst.$b, sb = src.$b, doff = dst.$o, soff = src.$o;
    if (
      typeof doff === "number" && typeof soff === "number" &&
      doff >= 0 && soff >= 0 &&
      typeof db === "object" && db !== null &&
      typeof sb === "object" && sb !== null &&
      doff + count <= db.length && soff + count <= sb.length &&
      (!_has_views || (db[globalThis.__rt._view_sym] === undefined && sb[globalThis.__rt._view_sym] === undefined))
    ) {
      const dBlk = globalThis.__rt._blk_get(db);
      if (db === sb) {
        if (doff === soff) return;
        if (dBlk === undefined || dBlk.typed === undefined || dBlk.typed === db) {
          if (db instanceof Uint8Array) {
            if (dBlk !== undefined || ((!_has_freed_ta || db[globalThis.__rt._freed] !== true) && (!_has_retyped || db[globalThis.__rt._retyped] !== true))) {
              if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
              if (count <= 8) {
                if (doff > soff) { for (let i = count - 1; i >= 0; i--) db[doff + i] = db[soff + i]; }
                else { for (let i = 0; i < count; i++) db[doff + i] = db[soff + i]; }
              } else db.copyWithin(doff, soff, soff + count);
              return;
            }
          } else if (Array.isArray(db) && !(_has_boxed && db.length === 1 && globalThis.__rt._boxed.has(db)) && (dBlk === undefined || dBlk.split === undefined)) {
            if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
            if (count <= 8) {
              if (doff > soff) { for (let i = count - 1; i >= 0; i--) db[doff + i] = db[soff + i]; }
              else { for (let i = 0; i < count; i++) db[doff + i] = db[soff + i]; }
            } else db.copyWithin(doff, soff, soff + count);
            return;
          } else if (
            ArrayBuffer.isView(db) && !(db instanceof DataView) &&
            (dBlk !== undefined || ((!_has_freed_ta || db[globalThis.__rt._freed] !== true) && (!_has_retyped || db[globalThis.__rt._retyped] !== true)))
          ) {
            if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
            db.copyWithin(doff, soff, soff + count);
            return;
          }
        }
      } else {
        const sBlk = globalThis.__rt._blk_get(sb);
        if (
          (dBlk === undefined || dBlk.typed === undefined || dBlk.typed === db) &&
          (sBlk === undefined || sBlk.typed === undefined || sBlk.typed === sb)
        ) {
          if (db instanceof Uint8Array) {
            if (dBlk !== undefined || ((!_has_freed_ta || db[globalThis.__rt._freed] !== true) && (!_has_retyped || db[globalThis.__rt._retyped] !== true))) {
              if (sb instanceof Uint8Array && (sBlk !== undefined || ((!_has_freed_ta || sb[globalThis.__rt._freed] !== true) && (!_has_retyped || sb[globalThis.__rt._retyped] !== true)))) {
                if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
                if (count <= 32) { for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i]; }
                else db.set(soff === 0 && count === sb.length ? sb : sb.subarray(soff, soff + count), doff);
                return;
              }
              if (Array.isArray(sb) && (dBlk === undefined || dBlk.es === 1) && (sBlk === undefined || (sBlk.es === 1 && sBlk.split === undefined))) {
                if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
                for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i];
                return;
              }
            }
          } else if (Array.isArray(db) && !(_has_boxed && db.length === 1 && globalThis.__rt._boxed.has(db)) && (dBlk === undefined || dBlk.split === undefined)) {
            if (Array.isArray(sb) && (sBlk === undefined || sBlk.split === undefined)) {
              if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
              for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i];
              return;
            }
            if (sb instanceof Uint8Array && (dBlk === undefined || dBlk.es === 1)
                && (sBlk !== undefined ? sBlk.es === 1 : ((!_has_freed_ta || sb[globalThis.__rt._freed] !== true) && (!_has_retyped || sb[globalThis.__rt._retyped] !== true)))) {
              if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
              for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i];
              return;
            }
          } else if (
            ArrayBuffer.isView(db) && !(db instanceof DataView) &&
            ArrayBuffer.isView(sb) && db.constructor === sb.constructor &&
            (dBlk !== undefined || ((!_has_freed_ta || db[globalThis.__rt._freed] !== true) && (!_has_retyped || db[globalThis.__rt._retyped] !== true))) &&
            (sBlk !== undefined || ((!_has_freed_ta || sb[globalThis.__rt._freed] !== true) && (!_has_retyped || sb[globalThis.__rt._retyped] !== true)))
          ) {
            if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
            if (count <= 32) { for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i]; }
            else db.set(soff === 0 && count === sb.length ? sb : sb.subarray(soff, soff + count), doff);
            return;
          }
        }
      }
    }
  }
  globalThis.__rt._copy_slow(dst, src, count, clone, plain, true);
};
globalThis.__rt._copy_slow = (dst, src, count, clone, plain, overlap) => {
  if (typeof dst === "number" && globalThis.__rt._live_addrs !== null && dst >= 4096) {
    dst = globalThis.__rt.resolve_addr(dst);
  }
  if (typeof src === "number" && globalThis.__rt._live_addrs !== null && src >= 4096) {
    src = globalThis.__rt.resolve_addr(src);
  }
  if (clone === undefined && globalThis.__rt._split_of !== null) {
    const sp = globalThis.__rt._split_copy_pair(dst, src, count);
    if (sp !== undefined) {
      dst = sp.dst; src = sp.src; count = sp.count; clone = sp.cl;
    }
  }
  if (globalThis.__rt._has_w && globalThis.__rt._copy_window(dst, src, count, clone, plain, overlap)) return;
  if (
    !overlap &&
    clone === undefined &&
    count > 1 &&
    typeof dst === "object" && dst !== null && typeof src === "object" && src !== null &&
    dst.$s === undefined && src.$s === undefined && dst.$w === undefined && src.$w === undefined
  ) {
    let db = dst.$b, doff = dst.$o;
    const sb = src.$b, soff = src.$o;
    if (doff === 0 && db !== null && typeof db === "object" && globalThis.__rt._field_view_of !== null) {
      const fv = globalThis.__rt._field_view_of.get(db);
      if (fv !== undefined) { db = fv.obj; doff = fv.key; }
    }
    if (
      typeof doff === "string" && typeof soff === "number" &&
      db !== null && typeof db === "object" &&
      (!Object.prototype.hasOwnProperty.call(db, doff) || db[doff] === undefined) &&
      sb !== null && typeof sb === "object" &&
      (Array.isArray(sb) || ArrayBuffer.isView(sb))
    ) {
      const sBlk = globalThis.__rt._blk_get(sb);
      if (
        (sBlk !== undefined && sBlk.es === count) ||
        (soff === 0 && sb.length === 1 && ((_has_boxed && globalThis.__rt._boxed.has(sb)) || (sb[0] !== null && typeof sb[0] === "object")))
      ) {
        globalThis.__rt._set_prop(db, doff, sb[soff]);
        return;
      }
    }
  }
  if (
    globalThis.__rt._unscale_refuse_of !== null &&
    typeof dst === "object" && dst !== null &&
    typeof src === "object" && src !== null &&
    dst.$s === undefined && src.$s === undefined &&
    dst.$w === undefined && src.$w === undefined
  ) {
    const dUr = dst.$b !== null && typeof dst.$b === "object" ? globalThis.__rt._unscale_refuse_of.get(dst.$b) : undefined;
    const sUr = src.$b !== null && typeof src.$b === "object" ? globalThis.__rt._unscale_refuse_of.get(src.$b) : undefined;
    const isByteUr = (ur) =>
      ur !== undefined && ur.origScale === undefined && ur.msg === undefined &&
      ur.buf !== null && typeof ur.buf === "object";
    if (isByteUr(dUr) && isByteUr(sUr) && dUr.size === sUr.size && typeof dst.$o === "number" && typeof src.$o === "number") {
      const nBytes = count * dUr.size;
      const dBase = dUr.off + dst.$o * dUr.size;
      const sBase = sUr.off + src.$o * sUr.size;
      if (overlap && dUr.buf === sUr.buf && dBase > sBase) {
        for (let k = nBytes - 1; k >= 0; k--) dUr.buf[dBase + k] = sUr.buf[sBase + k];
      } else {
        for (let k = 0; k < nBytes; k++) dUr.buf[dBase + k] = sUr.buf[sBase + k];
      }
      return;
    }
    const op = overlap ? "copy" : "copy_nonoverlapping";
    if (isByteUr(sUr) && dUr === undefined && typeof src.$o === "number") {
      const d = globalThis.__rt._run(dst, count, op);
      if (typeof d.off === "number") {
        const sz = sUr.size;
        for (let i = 0; i < count; i++) {
          const raw = new Uint8Array(sz);
          const sBase = sUr.off + (src.$o + i) * sz;
          for (let k = 0; k < sz; k++) raw[k] = sUr.buf[sBase + k];
          d.buf[d.off + i] = { [globalThis.__rt._untyped_raw_sym]: raw };
        }
        return;
      }
    }
    if (isByteUr(dUr) && sUr === undefined && typeof dst.$o === "number") {
      const s = globalThis.__rt._run(src, count, op);
      if (typeof s.off === "number") {
        const sz = dUr.size;
        let allRaw = true;
        for (let i = 0; i < count; i++) {
          const el = s.buf[s.off + i];
          if (el === null || typeof el !== "object" || !(el[globalThis.__rt._untyped_raw_sym] instanceof Uint8Array) || el[globalThis.__rt._untyped_raw_sym].length !== sz) {
            allRaw = false;
            break;
          }
        }
        if (allRaw) {
          for (let i = 0; i < count; i++) {
            const raw = s.buf[s.off + i][globalThis.__rt._untyped_raw_sym];
            const dBase = dUr.off + (dst.$o + i) * sz;
            for (let k = 0; k < sz; k++) dUr.buf[dBase + k] = raw[k];
          }
          return;
        }
      }
    }
  }
  let effCl = clone, fromNs = false;
  if (clone === undefined && globalThis.__rt._bv !== null) {
    const r = globalThis.__rt._bv.prep_copy_pair(dst, src, count);
    dst = r.dst; src = r.src; fromNs = r.fromNs; effCl = r.cl;
  }
  if (globalThis.__rt._op !== null && dst.$s !== src.$s && globalThis.__rt._opaque_copy(dst, src, count, effCl, plain)) return;
  const op = overlap ? "copy" : "copy_nonoverlapping";
  globalThis.__rt._scales(dst, src, op);
  const d = globalThis.__rt._run(dst, count, op);
  const s = globalThis.__rt._run(src, count, op);
  if (!fromNs && effCl === undefined && dst.$s === undefined && src.$s === undefined) {
    if (globalThis.__rt._opaque_bytes !== null && typeof d.off === "number" && typeof s.off === "number") {
      globalThis.__rt._opaque_prop(d.buf, d.off, s.buf, s.off, s.n);
    }
    const dBlk = globalThis.__rt._blk_get(d.buf);
    if (dBlk !== undefined && dBlk.es === 1 && dBlk.fresh) dBlk.fresh = false;
  }
  if (overlap && effCl === undefined && d.buf === s.buf && (Array.isArray(d.buf) || ArrayBuffer.isView(d.buf))
      && (ArrayBuffer.isView(d.buf) || globalThis.__rt._bv === null || !globalThis.__rt._bv.is_bv(d.buf))) {
    d.buf.copyWithin(d.off, s.off, s.off + s.n);
    return;
  }
  if (effCl === undefined && ArrayBuffer.isView(d.buf) && ArrayBuffer.isView(s.buf)
      && d.buf.constructor === s.buf.constructor) {
    d.buf.set(s.buf.subarray(s.off, s.off + s.n), d.off);
    return;
  }
  const unwrapCopyBuf = (b) => {
    let seen = 0;
    while (seen < 8 && b !== null && typeof b === "object") {
      const next = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(b) : b;
      if (next !== b) { b = next; seen++; continue; }
      const sv = globalThis.__rt._sign_view_of !== null ? globalThis.__rt._sign_view_of.get(b) : undefined;
      if (sv !== undefined) { b = sv; seen++; continue; }
      const pv = globalThis.__rt._pod_view_of !== null ? globalThis.__rt._pod_view_of.get(b) : undefined;
      if (pv !== undefined) { b = pv.orig !== undefined ? pv.orig.$b : pv.buf; seen++; continue; }
      break;
    }
    return b;
  };
  let down = false;
  if (overlap && typeof d.off === "number" && typeof s.off === "number") {
    const db = unwrapCopyBuf(d.buf);
    const sb = unwrapCopyBuf(s.buf);
    if (db === sb) {
      down = d.off > s.off;
    } else if (ArrayBuffer.isView(db) && ArrayBuffer.isView(sb) && db.buffer === sb.buffer) {
      const dByte = db.byteOffset + d.off * (db.BYTES_PER_ELEMENT || 1);
      const sByte = sb.byteOffset + s.off * (sb.BYTES_PER_ELEMENT || 1);
      down = dByte > sByte;
    }
  }
  if (typeof d.off === "string" || typeof s.off === "string") {
    if (s.n === 0) return;
    const sv = typeof s.off === "string" && !Object.prototype.hasOwnProperty.call(s.buf, s.off) ? undefined : s.buf[s.off];
    if (effCl === undefined && (fromNs || globalThis.__rt._rebinds(dst, d.buf, s))) {
      globalThis.__rt._set_prop(d.buf, d.off, sv);
      return;
    }
    const each = typeof effCl === "function" ? (fromNs ? (v) => (v === null || typeof v !== "object" ? v : effCl(v)) : effCl) : (v) => v;
    if (plain) {
      globalThis.__rt._set_prop(d.buf, d.off, each(sv));
      return;
    }
    globalThis.__rt._put(d.buf, d.off, each(sv), globalThis.__rt._blk_get(d.buf) !== undefined);
    return;
  }
  if (effCl === undefined && (fromNs || globalThis.__rt._rebinds(dst, d.buf, s))) {
    if (down) { for (let i = s.n - 1; i >= 0; i--) d.buf[d.off + i] = s.buf[s.off + i]; }
    else { for (let i = 0; i < s.n; i++) d.buf[d.off + i] = s.buf[s.off + i]; }
    return;
  }
  const each = typeof effCl === "function" ? (fromNs ? (v) => (v === null || typeof v !== "object" ? v : effCl(v)) : effCl) : (v) => v;
  if (plain) {
    if (down) { for (let i = s.n - 1; i >= 0; i--) d.buf[d.off + i] = each(s.buf[s.off + i]); }
    else { for (let i = 0; i < s.n; i++) d.buf[d.off + i] = each(s.buf[s.off + i]); }
    return;
  }
  const put = globalThis.__rt._put;
  const dIsHeap = globalThis.__rt._blk_get(d.buf) !== undefined;
  if (down) { for (let i = s.n - 1; i >= 0; i--) put(d.buf, d.off + i, each(s.buf[s.off + i]), dIsHeap); }
  else { for (let i = 0; i < s.n; i++) put(d.buf, d.off + i, each(s.buf[s.off + i]), dIsHeap); }
};
// Straddling World-2 <-> World-1 copy for `bool` / `MaybeUninit<bool>` (`es === -1`):
// maps `0`/`1` to strict JS `false`/`true` when writing into World-1 while preserving
// raw non-`0`/`1` bytes losslessly in both directions.
function _w2_copy_bool(u8, dst, src, count, dW2) {
  if (dW2) {
    if (typeof src === "number" && globalThis.__rt._live_addrs !== null && src >= 4096) {
      src = globalThis.__rt.resolve_addr(src);
    }
    const s = globalThis.__rt._run(src, count, "copy");
    const doff = dst & 0x7fffffff;
    if (typeof s.off === "string") {
      const v = Object.prototype.hasOwnProperty.call(s.buf, s.off) ? s.buf[s.off] : undefined;
      u8[doff] = typeof v === "number" ? v & 255 : v ? 1 : 0;
      return;
    }
    for (let i = 0; i < s.n; i++) {
      const v = s.buf[s.off + i];
      u8[doff + i] = typeof v === "number" ? v & 255 : v ? 1 : 0;
    }
    return;
  }
  if (typeof dst === "number" && globalThis.__rt._live_addrs !== null && dst >= 4096) {
    dst = globalThis.__rt.resolve_addr(dst);
  }
  const d = globalThis.__rt._run(dst, count, "copy");
  const dBlk = globalThis.__rt._blk_get(d.buf);
  if (dBlk !== undefined && dBlk.es === 1 && dBlk.fresh) dBlk.fresh = false;
  const soff = src & 0x7fffffff;
  if (typeof d.off === "string") {
    const b = u8[soff];
    globalThis.__rt._set_prop(d.buf, d.off, b === 0 ? false : b === 1 ? true : b);
    return;
  }
  for (let i = 0; i < d.n; i++) {
    const b = u8[soff + i];
    d.buf[d.off + i] = b === 0 ? false : b === 1 ? true : b;
  }
}

// Whether an element move with no `clone` into `buf` (the buffer of the
// destination `dst`, the source run being `s`) rebinds each place, an
// assignment, rather than writing into the object already there (`_put`).
//
// Only an aggregate held BY VALUE is written into its place, and the compiler
// says when the element is one: it hands over `clone`. Every other element is a
// value that names something else -- a reference to an aggregate is that
// aggregate's own object, a raw pointer or a `Box` is a slot record, a `&[T]`
// or a `&dyn Trait` is a fat one -- and writing it into the object in the place
// would overwrite the *pointee*: `[&P; 2].swap(0, 1)` would copy one `P` over
// the other instead of exchanging the two references. Two destinations keep
// `_put` whatever the element is:
//
//   * a `__rt.box` buffer is not a buffer but the one place standing for a
//     local, which still names the object in it (what makes
//     `ptr::copy(.., &mut local, 1)` reach the local). It holds one element, so
//     only a move of one object can be written into it;
//   * a byte view (`sc`) counts bytes of elements that the pointee type -- a
//     `u8` -- does not describe, so the absence of `clone` says nothing about
//     them.
globalThis.__rt._rebinds = (dst, buf, s) => {
  if (dst.$s !== undefined) return false;
  const first = s.buf[s.off];
  return s.n !== 1 || first === null || typeof first !== "object" ||
    !(_has_boxed && globalThis.__rt._boxed.has(buf));
};

// The one element store the copies share for an aggregate held by value (see
// `_rebinds`), and the one place where storing is not an assignment.
//
// A `__rt.box` buffer is not a buffer: it is the single place that stands for a
// local whose address was taken, and the local still names the *object* that was
// in it. Storing a new object there would leave the local looking at the old
// one, so the object is overwritten in place instead -- which is the deref
// table's "object" row, and what makes `ptr::swap(&mut local, ..)` and
// `ptr::write(p, ..)` reach the local.
//
// An element of a real buffer is rebound, because there the place is what
// pointers name: a slot reads `buf[off]`, so it sees the new object, while an
// aggregate *read* out of the buffer was copied on the way out (`read_via_copy`)
// and is nobody's alias.
globalThis.__rt._put = (buf, off, value, heap) => {
  if (typeof off === "number" && (value === null || typeof value !== "object")) {
    buf[off] = value;
    return;
  }
  if (globalThis.__rt._pod_view_of !== null && globalThis.__rt._pod_view_of.has(buf)) {
    buf[off] = value;
    return;
  }
  if (typeof off === "number" && heap === false) {
    const old = buf[off];
    if (old !== null && typeof old === "object") {
      if (old instanceof Map || old instanceof Set || value instanceof Map || value instanceof Set) {
        buf[off] = value;
      } else if (old !== value) {
        globalThis.__rt.overwrite(old, value);
      }
    } else {
      buf[off] = value;
    }
    return;
  }
  if (off === "__proto__") {
    value = _put_proto(buf, value);
  } else {
    const old = typeof off === "string" && !Object.prototype.hasOwnProperty.call(buf, off) ? undefined : buf[off];
    if (old !== null && typeof old === "object" && value !== null && typeof value === "object") {
      if (old instanceof Map || old instanceof Set || value instanceof Map || value instanceof Set) {
        buf[off] = value;
      } else {
        if (old !== value) globalThis.__rt.overwrite(old, value);
        value = old;
      }
    } else {
      buf[off] = value;
    }
  }
  // An aggregate stored into a **heap block** remembers where it lives, so that
  // `box` hands back that place rather than inventing a buffer of one.
  //
  // `Box<dyn Trait>` is why. Its data half is the *reference* to the concrete
  // value, which for an aggregate is the object itself, so the slot naming the
  // allocation is not in the fat pointer any more -- and dropping the box has to
  // find it again to free the block. Only a heap block is registered: for every
  // other buffer, a raw pointer made from a bare object is not expected to name
  // the place the object happens to sit in.
  if (
    value !== null && typeof value === "object" &&
    globalThis.__rt._boxes !== null &&
    (heap !== undefined ? heap : globalThis.__rt._blk_get(buf) !== undefined) &&
    !globalThis.__rt._boxes.has(value)
  ) {
    globalThis.__rt._boxes.set(value, { $b: buf, $o: off });
  }
};
function _put_proto(buf, value) {
  const old = Object.prototype.hasOwnProperty.call(buf, "__proto__") ? buf["__proto__"] : undefined;
  if (old !== null && typeof old === "object" && value !== null && typeof value === "object") {
    if (old !== value) globalThis.__rt.overwrite(old, value);
    return old;
  }
  Object.defineProperty(buf, "__proto__", {
    value,
    writable: true,
    enumerable: true,
    configurable: true,
  });
  return value;
}

// _put_tracked(buf, off, value): element store for aggregate types that DO participate
// in `_boxes` lookup, registering `{ buf, off }` directly without a `_blk_get` lookup.
globalThis.__rt._put_tracked = (buf, off, value) => {
  if (typeof off === "number" && (value === null || typeof value !== "object")) {
    buf[off] = value;
    return;
  }
  if (globalThis.__rt._pod_view_of !== null && globalThis.__rt._pod_view_of.has(buf)) {
    buf[off] = value;
    return;
  }
  const isProto = off === "__proto__";
  const old = typeof off === "string" && !Object.prototype.hasOwnProperty.call(buf, off) ? undefined : buf[off];
  if (old !== null && typeof old === "object" && value !== null && typeof value === "object") {
    if (old instanceof Map || old instanceof Set || value instanceof Map || value instanceof Set) {
      if (isProto) {
        Object.defineProperty(buf, off, {
          value,
          writable: true,
          enumerable: true,
          configurable: true,
        });
      } else {
        buf[off] = value;
      }
    } else {
      if (old !== value) globalThis.__rt.overwrite(old, value);
      value = old;
    }
  } else if (isProto) {
    Object.defineProperty(buf, off, {
      value,
      writable: true,
      enumerable: true,
      configurable: true,
    });
  } else {
    buf[off] = value;
  }
  if (value !== null && typeof value === "object" && globalThis.__rt._boxes !== null && !globalThis.__rt._boxes.has(value)) {
    globalThis.__rt._boxes.set(value, { $b: buf, $o: off });
  }
};

// dyn_from_raw(data, meta): constructs `{ $p, $m }` for `ptr::from_raw_parts::<dyn Trait>`
// (`aggregate_raw_ptr`). Vtable methods expect indirect concrete values in reference form
// (the JS object itself), whereas raw pointer creation (`&raw const x as *const ()`) wraps
// an indirect value in a `__rt.box` slot `{ $b: [obj], $o: 0 }` or heap slot. Unwrap back
// to the concrete indirect object when `data` is a boxed or heap-tracked indirect slot.
globalThis.__rt.dyn_from_raw = (data, meta) => {
  if (data !== null && typeof data === "object" && typeof data.$o === "number" && data.$o < 0) {
    const fb = globalThis.__rt._extract_field_back(data);
    if (fb !== undefined && fb.$fp !== null && typeof fb.$fp === "object") {
      const fv = globalThis.__rt._field_view_of !== null ? globalThis.__rt._field_view_of.get(data.$b) : undefined;
      let match = fv !== undefined && fv.bo !== undefined && fv.bo === -fb.$bo;
      if (!match && globalThis.__rt._boxes !== null && globalThis.__rt._boxed.has(data.$b)) {
        const held = data.$b[0];
        if (held !== null && typeof held === "object") {
          const hs = globalThis.__rt._boxes.get(held);
          if (hs !== undefined && hs.$f === 1 && hs.$bo !== undefined && hs.$bo === -fb.$bo) {
            match = true;
          }
        }
      }
      if (match) {
        const parentSlot = globalThis.__rt._boxes !== null ? globalThis.__rt._boxes.get(fb.$fp) : undefined;
        if (parentSlot !== undefined && parentSlot.$b[parentSlot.$o] === fb.$fp) {
          return { $p: parentSlot, $m: meta };
        }
        return { $p: globalThis.__rt.box(fb.$fp), $m: meta };
      }
    }
  }
  if (
    data !== null && typeof data === "object" &&
    "$b" in data && "$o" in data &&
    data.$w === undefined &&
    data.$f === undefined && data.$pr === undefined
  ) {
    const targetSize = Array.isArray(meta) && typeof meta[1] === "number" ? meta[1] : undefined;
    if (globalThis.__rt._blocks !== null && typeof data.$o === "number" && data.$b !== null && typeof data.$b === "object") {
      const rawBuf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(data.$b) : data.$b;
      const blk = globalThis.__rt._blk_get(rawBuf);
      if (blk !== undefined && !blk.fresh && blk.hdr === undefined) {
        const isRaw = blk.typed !== undefined && rawBuf !== blk.typed;
        const byteOff = (isRaw || data.$s !== undefined || rawBuf !== data.$b) ? data.$o : data.$o * blk.es;
        let resolvedSlot = null;
        if (globalThis.__rt._region_of !== null && blk.regions !== undefined) {
          const reg = globalThis.__rt._region_find_at(blk, byteOff);
          if (reg !== undefined) {
            if (reg.es === 1 && targetSize !== undefined && targetSize > 1 && byteOff + targetSize <= reg.end) {
              const evOff = byteOff - reg.byteBase;
              const ev = globalThis.__rt._element_view(reg.buf, evOff, targetSize, 1);
              if (globalThis.__rt._boxes !== null) {
                globalThis.__rt._boxes.set(ev, { $b: reg.buf, $o: evOff });
              }
              return { $p: ev, $m: meta };
            }
            if ((byteOff - reg.byteBase) % reg.es === 0) {
              resolvedSlot = { $b: reg.buf, $o: (byteOff - reg.byteBase) / reg.es };
            }
          }
        } else if (globalThis.__rt._split_of !== null && blk.split !== undefined && blk.split.tail === true) {
          const sp = blk.split;
          if (byteOff >= sp.pad && byteOff < sp.end && (byteOff - sp.pad) % sp.es === 0) {
            resolvedSlot = { $b: sp.buf, $o: (byteOff - sp.pad) / sp.es };
          }
        } else if ((isRaw || data.$s !== undefined) && blk.es > 0 && byteOff % blk.es === 0) {
          const active = blk.typed !== undefined ? blk.typed : rawBuf;
          if (targetSize === undefined || targetSize === blk.es || targetSize === 0) {
            resolvedSlot = { $b: active, $o: byteOff / blk.es };
          }
        }
        if (resolvedSlot !== null) {
          if (targetSize === 0) {
            return { $p: data, $m: meta };
          }
          const held = resolvedSlot.$b[resolvedSlot.$o];
          if (
            held !== null && held !== undefined && typeof held === "object" &&
            !("$b" in held && "$o" in held) &&
            !("$p" in held && "$m" in held)
          ) {
            if (globalThis.__rt._boxes !== null) {
              globalThis.__rt._boxes.set(held, resolvedSlot);
            }
            return { $p: held, $m: meta };
          }
          return { $p: resolvedSlot, $m: meta };
        }
      }
    }
    if (data.$s === undefined) {
      if (data.$o === 0 && globalThis.__rt._field_view_of !== null) {
        const fv = globalThis.__rt._field_view_of.get(data.$b);
        if (fv !== undefined && fv.f && fv.obj !== null && typeof fv.obj === "object") {
          const inner = fv.obj[fv.key];
          if (
            inner !== null &&
            inner !== undefined &&
            typeof inner === "object" &&
            !("$b" in inner && "$o" in inner) &&
            !("$p" in inner && "$m" in inner)
          ) {
            return { $p: inner, $m: meta };
          }
        }
      }
      if (globalThis.__rt._boxed.has(data.$b)) {
        return { $p: data.$b[data.$o], $m: meta };
      }
      const held = data.$b[data.$o];
      if (
        held !== null && typeof held === "object" &&
        !("$b" in held && "$o" in held) &&
        !("$p" in held && "$m" in held) &&
        globalThis.__rt._boxes !== null
      ) {
        const slot = globalThis.__rt._boxes.get(held);
        if (slot !== undefined && slot.$b === data.$b) {
          return { $p: held, $m: meta };
        }
      }
    }
  }
  return { $p: data, $m: meta };
};

// copy_nonoverlapping(dst, src, count): the same move, without the overlap, so
// the direction never matters.
globalThis.__rt.copy_nonoverlapping = (dst, src, count, clone, plain, es) => {
  if (count === 0) return;
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const dW2 = typeof dst === "number" && (dst | 0) < 0;
    const sW2 = typeof src === "number" && (src | 0) < 0;
    if (dW2 && sW2) {
      const doff = dst & 0x7fffffff;
      const soff = src & 0x7fffffff;
      if (doff !== soff) {
        const bytes = es > 1 ? count * es : count;
        globalThis.__rt._w2.u8.copyWithin(doff, soff, soff + bytes);
      }
      return;
    }
    if (dW2 || sW2) {
      if (es === -1) {
        _w2_copy_bool(globalThis.__rt._w2.u8, dst, src, count, dW2);
        return;
      }
      globalThis.__rt._w2.copy(dst, src, count, clone, plain, es);
      return;
    }
  }
  if (globalThis.__rt._opaque_bytes !== null) {
    globalThis.__rt._copy_slow(dst, src, count, clone, plain, false);
    return;
  }
  if (
    clone === undefined &&
    typeof dst === "object" && dst !== null &&
    typeof src === "object" && src !== null &&
    dst.$s === undefined && src.$s === undefined &&
    dst.$w === undefined && src.$w === undefined
  ) {
    const db = dst.$b, sb = src.$b, doff = dst.$o, soff = src.$o;
    if (
      typeof doff === "number" && typeof soff === "number" &&
      doff >= 0 && soff >= 0 &&
      typeof db === "object" && db !== null &&
      typeof sb === "object" && sb !== null &&
      doff + count <= db.length && soff + count <= sb.length &&
      (!_has_views || (db[globalThis.__rt._view_sym] === undefined && sb[globalThis.__rt._view_sym] === undefined))
    ) {
      const dBlk = globalThis.__rt._blk_get(db), sBlk = globalThis.__rt._blk_get(sb);
      if (
        (dBlk === undefined || dBlk.typed === undefined || dBlk.typed === db) &&
        (sBlk === undefined || sBlk.typed === undefined || sBlk.typed === sb)
      ) {
        if (db instanceof Uint8Array) {
          if (dBlk !== undefined || ((!_has_freed_ta || db[globalThis.__rt._freed] !== true) && (!_has_retyped || db[globalThis.__rt._retyped] !== true))) {
            if (sb instanceof Uint8Array && (sBlk !== undefined || ((!_has_freed_ta || sb[globalThis.__rt._freed] !== true) && (!_has_retyped || sb[globalThis.__rt._retyped] !== true)))) {
              if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
              if (count <= 32) { for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i]; }
              else db.set(soff === 0 && count === sb.length ? sb : sb.subarray(soff, soff + count), doff);
              return;
            }
            if (Array.isArray(sb) && (dBlk === undefined || dBlk.es === 1) && (sBlk === undefined || (sBlk.es === 1 && sBlk.split === undefined))) {
              if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
              for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i];
              return;
            }
          }
        } else if (Array.isArray(db) && !(_has_boxed && db.length === 1 && globalThis.__rt._boxed.has(db)) && (dBlk === undefined || dBlk.split === undefined)) {
          if (Array.isArray(sb) && (sBlk === undefined || sBlk.split === undefined)) {
            if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
            for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i];
            return;
          }
          if (sb instanceof Uint8Array && (dBlk === undefined || dBlk.es === 1)
              && (sBlk !== undefined ? sBlk.es === 1 : ((!_has_freed_ta || sb[globalThis.__rt._freed] !== true) && (!_has_retyped || sb[globalThis.__rt._retyped] !== true)))) {
            if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
            for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i];
            return;
          }
        } else if (
          ArrayBuffer.isView(db) && !(db instanceof DataView) &&
          ArrayBuffer.isView(sb) && db.constructor === sb.constructor &&
          (dBlk !== undefined || ((!_has_freed_ta || db[globalThis.__rt._freed] !== true) && (!_has_retyped || db[globalThis.__rt._retyped] !== true))) &&
          (sBlk !== undefined || ((!_has_freed_ta || sb[globalThis.__rt._freed] !== true) && (!_has_retyped || sb[globalThis.__rt._retyped] !== true)))
        ) {
          if (dBlk !== undefined && dBlk.fresh) dBlk.fresh = false;
          if (count <= 32) { for (let i = 0; i < count; i++) db[doff + i] = sb[soff + i]; }
          else db.set(soff === 0 && count === sb.length ? sb : sb.subarray(soff, soff + count), doff);
          return;
        }
      }
    }
  }
  globalThis.__rt._copy_slow(dst, src, count, clone, plain, false);
};

// _copy_window(dst, src, count, clone, plain, overlapping): handles `copy` and
// `copy_nonoverlapping` when either side is a flat `$w` array window slot
// (`{ $b, $o, $w: W }`), copying `count` arrays of width `W` element by element
// without writing a nested JS Array into flat scalar slot 0.
globalThis.__rt._copy_window = (dst, src, count, clone, plain, overlapping) => {
  const dw = dst !== null && typeof dst === "object" ? dst.$w : undefined;
  const sw = src !== null && typeof src === "object" ? src.$w : undefined;
  if (dw === undefined && sw === undefined) return false;
  const w = dw !== undefined ? dw : sw;
  if (w === 0 || count === 0) return true;
  const op = overlapping ? "copy" : "copy_nonoverlapping";
  if (typeof dst.$o === "string" && count > 1) {
    throw __rt.abort_error(new Error("mires: " + op + " of " + count + " elements into a single field"));
  }
  if (typeof src.$o === "string" && count > 1) {
    throw __rt.abort_error(new Error("mires: " + op + " of " + count + " elements from a single field"));
  }
  if (dst.$b !== null && typeof dst.$b === "object") {
    const dBlk = globalThis.__rt._blk_get(dst.$b);
    if (dBlk !== undefined && dBlk.es === 1 && dBlk.fresh) dBlk.fresh = false;
  }
  const readOne = (i) => {
    const sSlot = sw !== undefined
      ? { $b: src.$b, $o: src.$o + i * w, $w: w }
      : (typeof src.$o === "string" ? src : { $b: src.$b, $o: src.$o + i });
    let v = globalThis.__rt.read_array(sSlot, w);
    if (v !== undefined && typeof clone === "function") v = clone(v);
    return v;
  };
  const writeOne = (i, v) => {
    const dSlot = dw !== undefined
      ? { $b: dst.$b, $o: dst.$o + i * w, $w: w }
      : (typeof dst.$o === "string" ? dst : { $b: dst.$b, $o: dst.$o + i });
    const indirect = typeof clone === "function" && v !== undefined && v.length > 0 && v[0] !== null && typeof v[0] === "object";
    globalThis.__rt.write_array(dSlot, v, indirect, plain);
  };
  if (overlapping && count > 1 && (dw === undefined) !== (sw === undefined)) {
    const snap = new Array(count);
    for (let i = 0; i < count; i++) snap[i] = readOne(i);
    for (let i = 0; i < count; i++) writeOne(i, snap[i]);
    return true;
  }
  const dRaw = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(dst.$b) : dst.$b;
  const sRaw = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(src.$b) : src.$b;
  if (overlapping && dw !== undefined && sw !== undefined && dRaw === sRaw && dst.$o === src.$o) {
    return true;
  }
  const down = overlapping && dw !== undefined && sw !== undefined && dRaw === sRaw && dst.$o > src.$o;
  if (down) {
    for (let i = count - 1; i >= 0; i--) writeOne(i, readOne(i));
  } else {
    for (let i = 0; i < count; i++) writeOne(i, readOne(i));
  }
  return true;
};

// write_bytes(dst, byte, count): sets `count` elements to the value that byte
// pattern denotes, which is only a value this model can name for a byte-sized
// or all-zero pointee.
//
// `zero` is the pointee's zero and is absent for a one byte pointee, where the
// pattern *is* the value (the backend has already read it with the pointee's
// signedness). With it, only a zero pattern has a name: `0x01` repeated over a
// four byte integer is `16843009`, which is arithmetic on a representation this
// model does not have.
globalThis.__rt.write_bytes = (dst, byte, count, zero, es) => {
  if (count === 0) return;
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && typeof dst === "number" && (dst | 0) < 0) {
    const off = dst & 0x7fffffff;
    globalThis.__rt._w2.u8.fill(byte & 255, off, off + (es > 1 ? count * es : count));
    return;
  }
  if (typeof dst === "number" && globalThis.__rt._live_addrs !== null && dst >= 4096) {
    dst = globalThis.__rt.resolve_addr(dst, zero === undefined ? 1 : undefined);
  }
  let value = byte;
  if (globalThis.__rt._wb_has_agg && zero !== undefined) {
    if (typeof zero === "function") {
      value = zero(byte & 255);
    } else if (byte !== 0) {
      const filled = globalThis.__rt._wb_pattern(dst, byte, zero, es);
      if (filled === undefined) {
        throw __rt.abort_error(new Error(
          "mires: `write_bytes` of the byte " + byte +
            " over a pointee that is wider than a byte (only zero has a value there)",
        ));
      }
      value = filled;
    } else {
      value = zero;
    }
  }
  if (globalThis.__rt._has_w && typeof dst === "object" && dst !== null && dst.$w !== undefined) {
    const w = dst.$w;
    if (w === 0) return;
    if (dst.$b !== null && typeof dst.$b === "object") {
      const blk = globalThis.__rt._blk_get(dst.$b);
      if (blk !== undefined && blk.es === 1 && blk.fresh) blk.fresh = false;
    }
    if (globalThis.__rt._wb_has_agg && (Array.isArray(value) || ArrayBuffer.isView(value))) {
      for (let i = 0; i < count; i++) {
        globalThis.__rt.write_array({ $b: dst.$b, $o: dst.$o + i * w, $w: w }, value);
      }
    } else {
      const total = count * w;
      let fillBuf = dst.$b;
      let fillOff = dst.$o;
      let regHit = false;
      if (globalThis.__rt._rg !== null && _has_typed_blocks && fillBuf !== null && typeof fillBuf === "object" && typeof fillOff === "number") {
        const blk = globalThis.__rt._heap_block(fillBuf);
        if (blk !== undefined && blk.typed !== undefined && fillBuf !== blk.typed && blk.hdr === undefined) {
          const rb = globalThis.__rt._region_byte(blk, fillOff, total, total > 0);
          if (rb !== undefined) {
            fillBuf = rb.buf;
            fillOff -= rb.byteBase;
            regHit = true;
          }
        }
      }
      if (!regHit && globalThis.__rt._bv !== null) {
        fillBuf = globalThis.__rt._bv.raw_buf(fillBuf);
      }
      _write_bytes_fill(fillBuf, fillOff, total, value);
    }
    return;
  }
  if (typeof dst === "object" && dst !== null && dst.$s === undefined) {
    const db = dst.$b, doff = dst.$o;
    if (
      typeof db === "object" && db !== null &&
      typeof doff === "number" && doff >= 0 && doff + count <= db.length &&
      (!_has_views || db[globalThis.__rt._view_sym] === undefined) &&
      (zero !== undefined
        ? (Array.isArray(db) || (ArrayBuffer.isView(db) && !(db instanceof DataView)))
        : (db instanceof Uint8Array || db instanceof Int8Array || Array.isArray(db)))
    ) {
      const blk = globalThis.__rt._blk_get(db);
      if (
        blk === undefined
          ? (Array.isArray(db) || ((!_has_freed_ta || db[globalThis.__rt._freed] !== true) && (!_has_retyped || db[globalThis.__rt._retyped] !== true)))
          : ((zero !== undefined || blk.es === 1) && (blk.typed === undefined || blk.typed === db))
      ) {
        if (zero === undefined && blk !== undefined && blk.es === 1 && blk.fresh) {
          if (value === 0 && doff === 0 && count === blk.bytes) blk.zfill = true;
          blk.fresh = false;
        }
        _write_bytes_fill(db, doff, count, value);
        return;
      }
    }
  }
  if (zero === undefined && dst !== null && typeof dst === "object") {
    if (dst.$s !== undefined) {
      throw __rt.abort_error(new Error(
        "mires: `write_bytes` of the byte " + byte + " over the byte view of " +
          dst.$s + "-byte non-scalar elements",
      ));
    }
    if (globalThis.__rt._bv !== null) {
      dst = globalThis.__rt._bv.write_bytes(dst, byte, count);
    }
    if (dst !== null && typeof dst === "object" && dst.$b !== null && typeof dst.$b === "object") {
      const blk = globalThis.__rt._blk_get(dst.$b);
      if (blk !== undefined && blk.es === 1) blk.fresh = false;
    }
  }
  const d = globalThis.__rt._run(dst, count, "write_bytes");
  if (typeof d.off === "string") {
    if (d.n > 0) {
      if (globalThis.__rt._wb_has_agg) {
        globalThis.__rt._wb_fill_obj(d.buf, d.off, d.n, value, true);
      } else {
        globalThis.__rt._set_prop(d.buf, d.off, value);
      }
    }
    return;
  }
  _write_bytes_fill(d.buf, d.off, d.n, value);
};
function _write_bytes_fill(buf, off, n, value) {
  if (value === null || typeof value !== "object") {
    if (Array.isArray(buf) || (ArrayBuffer.isView(buf) && !(buf instanceof DataView))) {
      buf.fill(value, off, off + n);
    } else {
      for (let i = 0; i < n; i++) buf[off + i] = value;
    }
    return;
  }
  if (globalThis.__rt._wb_has_agg) {
    globalThis.__rt._wb_fill_obj(buf, off, n, value, false);
  }
}
globalThis.__rt._wb_pattern = (dst, byte, zero, es) => {
  const ub = byte & 255;
  if (ArrayBuffer.isView(zero) && !(zero instanceof DataView) && zero.BYTES_PER_ELEMENT === 1) {
    const name = zero.constructor && zero.constructor.name;
    if (name === "Uint8Array") {
      const out = new Uint8Array(zero.length);
      out.fill(ub);
      return out;
    }
    if (name === "Int8Array") {
      const out = new Int8Array(zero.length);
      out.fill((ub << 24) >> 24);
      return out;
    }
  }
  if (Array.isArray(zero) && zero.length > 0) {
    if (_write_bytes_is_bool_zero(zero)) {
      const bval = ub === 0 ? false : ub === 1 ? true : ub;
      return _write_bytes_fill_bool_arr(zero, bval);
    }
    const first = zero[0];
    if (
      (ArrayBuffer.isView(first) && !(first instanceof DataView) && first.BYTES_PER_ELEMENT === 1) ||
      Array.isArray(first)
    ) {
      const nested = new Array(zero.length);
      let allNested = true;
      for (let i = 0; i < zero.length; i++) {
        const sub = globalThis.__rt._wb_pattern(undefined, byte, zero[i], undefined);
        if (sub === undefined) {
          allNested = false;
          break;
        }
        nested[i] = sub;
      }
      if (allNested) return nested;
    }
    if (
      dst !== null &&
      typeof dst === "object" &&
      dst.$b !== null &&
      typeof dst.$b === "object" &&
      dst.$s === undefined &&
      dst.$w === undefined
    ) {
      const cur = typeof dst.$o === "string" && !Object.prototype.hasOwnProperty.call(dst.$b, dst.$o)
        ? undefined
        : dst.$b[dst.$o];
      if (ArrayBuffer.isView(cur) && !(cur instanceof DataView) && cur.BYTES_PER_ELEMENT === 1 && cur.length === zero.length) {
        const name = cur.constructor && cur.constructor.name;
        if (name === "Uint8Array") {
          const out = new Uint8Array(cur.length);
          out.fill(ub);
          return out;
        }
        if (name === "Int8Array") {
          const out = new Int8Array(cur.length);
          out.fill((ub << 24) >> 24);
          return out;
        }
      }
    }
  }
  return undefined;
};
function _write_bytes_is_bool_zero(v) {
  if (!Array.isArray(v) || v.length === 0) return false;
  for (let i = 0; i < v.length; i++) {
    const el = v[i];
    if (el !== false && !_write_bytes_is_bool_zero(el)) return false;
  }
  return true;
}
function _write_bytes_fill_bool_arr(v, bval) {
  const n = v.length;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = Array.isArray(v[i]) ? _write_bytes_fill_bool_arr(v[i], bval) : bval;
  }
  return out;
}
globalThis.__rt._wb_fill_obj = (buf, off, n, value, isStr) => {
  if (isStr) {
    const cur = Object.prototype.hasOwnProperty.call(buf, off) ? buf[off] : undefined;
    if (ArrayBuffer.isView(value) && ArrayBuffer.isView(cur) && cur.length === value.length) {
      cur.set(value);
    } else if (
      ArrayBuffer.isView(value) &&
      Array.isArray(cur) &&
      cur.length === value.length &&
      !(_has_boxed && globalThis.__rt._boxed.has(cur))
    ) {
      for (let j = 0; j < value.length; j++) cur[j] = value[j];
    } else if (
      Array.isArray(value) &&
      Array.isArray(cur) &&
      cur.length === value.length &&
      !(_has_boxed && globalThis.__rt._boxed.has(cur))
    ) {
      _write_bytes_assign_arr(cur, value);
    } else {
      globalThis.__rt._set_prop(buf, off, _write_bytes_clone(value));
    }
    return;
  }
  if (ArrayBuffer.isView(value)) {
    for (let i = 0; i < n; i++) {
      const cur = buf[off + i];
      if (
        ArrayBuffer.isView(cur) &&
        Object.prototype.toString.call(cur) === Object.prototype.toString.call(value) &&
        cur.length === value.length
      ) {
        cur.set(value);
      } else if (
        Array.isArray(cur) &&
        cur.length === value.length &&
        !(_has_boxed && globalThis.__rt._boxed.has(cur))
      ) {
        for (let j = 0; j < value.length; j++) cur[j] = value[j];
      } else {
        buf[off + i] = value.slice();
      }
    }
    return;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < n; i++) {
      const cur = buf[off + i];
      if (
        ArrayBuffer.isView(cur) &&
        !(cur instanceof DataView) &&
        cur.BYTES_PER_ELEMENT === 1 &&
        cur.length === value.length
      ) {
        cur.set(value);
      } else if (
        Array.isArray(cur) &&
        cur.length === value.length &&
        !(_has_boxed && globalThis.__rt._boxed.has(cur))
      ) {
        _write_bytes_assign_arr(cur, value);
      } else {
        buf[off + i] = _write_bytes_clone(value);
      }
    }
    return;
  }
  const isBoxed = _has_boxed && globalThis.__rt._boxed.has(buf);
  for (let i = 0; i < n; i++) {
    const cur = buf[off + i];
    if (isBoxed && cur !== null && typeof cur === "object") {
      globalThis.__rt.overwrite(cur, _write_bytes_clone(value));
    } else {
      buf[off + i] = _write_bytes_clone(value);
    }
  }
};
function _write_bytes_assign_arr(dstArr, srcArr) {
  for (let j = 0; j < srcArr.length; j++) {
    const sv = srcArr[j];
    const dv = dstArr[j];
    if (
      Array.isArray(sv) &&
      Array.isArray(dv) &&
      dv.length === sv.length &&
      !(_has_boxed && globalThis.__rt._boxed.has(dv))
    ) {
      _write_bytes_assign_arr(dv, sv);
    } else if (ArrayBuffer.isView(sv) && ArrayBuffer.isView(dv) && dv.length === sv.length) {
      dv.set(sv);
    } else {
      dstArr[j] = _write_bytes_clone(sv);
    }
  }
}
function _write_bytes_clone(v) {
  if (v === null || typeof v !== "object") return v;
  if (ArrayBuffer.isView(v)) return v.slice();
  if (Array.isArray(v)) {
    const n = v.length, out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = _write_bytes_clone(v[i]);
    return out;
  }
  const out = {};
  for (const k in v) {
    if (Object.prototype.hasOwnProperty.call(v, k)) globalThis.__rt._set_prop(out, k, _write_bytes_clone(v[k]));
  }
  return out;
}

// _bytes(p): a byte pointer as the byte view of its buffer. Usually it is one
// already: an unscaled slot over bytes, or the scaled slot an `as *const u8`
// cast made of an element pointer. The exception is the pointer a heap block
// was allocated as, which `RawVecInner` keeps as its `*mut u8`: once rustc's GVN
// folds `NonNull<u8> -> *const T -> *const u8` into one cast, `[u16] == [u16]`
// hands that stored pointer to `compare_bytes`. Into a block retyped to `es`-byte
// elements an unscaled pointer is keyed in elements (`_retype`), so its bytes
// are the scaled view `scale` would have made of it.
globalThis.__rt._bytes = (p) => {
  if (p === null || typeof p !== "object" || p.$s !== undefined) return p;
  if (globalThis.__rt._bv !== null) return globalThis.__rt._bv.bytes(p);
  const block = globalThis.__rt._heap_block(p.$b);
  if (block === undefined || block.hdr !== undefined) return p;
  if (block.typed !== undefined) {
    if (p.$b === block.typed) return p;
    return { $b: block.typed, $o: p.$o, $s: block.es };
  }
  if (block.es === 1) return p;
  return { $b: p.$b, $o: p.$o * block.es, $s: block.es };
};

// compare_bytes(a, b, count): the lexicographic comparison of `count` bytes, as
// a negative number, zero or a positive one. Unscaled byte buffers compare
// exactly -- the byte count is the element count, so the difference of two
// elements is the difference of two bytes, which is what `memcmp` returns and
// what the bytewise `PartialEq` of `str` and `[u8]` reads. Two scaled slots of
// equal `sc` compare element by element over `count / sc`, which is what makes
// `[i32] == [i32]` work; the sign of the answer is then the order of two whole
// elements rather than of their first differing byte, which no caller of this
// intrinsic looks at.
//
// Both pointers are byte pointers, and one may be the pointer a heap block was
// allocated as rather than a byte view of it (`_bytes`).
globalThis.__rt.compare_bytes = (a, b, count) => {
  if (count === 0) return 0;
  if (
    globalThis.__rt._w2 !== null && globalThis.__rt._w2.active &&
    ((typeof a === "number" && (a | 0) < 0) || (typeof b === "number" && (b | 0) < 0))
  ) {
    return globalThis.__rt._w2.cmp(a, b, count);
  }
  if (typeof a === "number" && globalThis.__rt._live_addrs !== null && a >= 4096) {
    a = globalThis.__rt.resolve_addr(a, 1);
  }
  if (typeof b === "number" && globalThis.__rt._live_addrs !== null && b >= 4096) {
    b = globalThis.__rt.resolve_addr(b, 1);
  }
  if (typeof a === "object" && a !== null && typeof b === "object" && b !== null) {
    const ab = a.$b, bb = b.$b, ao = a.$o, bo = b.$o;
    if (typeof ao === "number" && typeof bo === "number" && ao >= 0 && bo >= 0
        && typeof ab === "object" && ab !== null && typeof bb === "object" && bb !== null
        && (!_has_views || (ab[globalThis.__rt._view_sym] === undefined && bb[globalThis.__rt._view_sym] === undefined))) {
      const sc = a.$s;
      if (sc === undefined && b.$s === undefined) {
        if (ao + count <= ab.length && bo + count <= bb.length) {
          const aU8 = ab instanceof Uint8Array;
          const bU8 = bb instanceof Uint8Array;
          let aOk = false;
          if (aU8 || ab instanceof Int8Array) {
            const aBlk = globalThis.__rt._blk_get(ab);
            aOk = aBlk === undefined
              ? ((!_has_freed_ta || ab[globalThis.__rt._freed] !== true) && (!_has_retyped || ab[globalThis.__rt._retyped] !== true))
              : (aBlk.es === 1 && (aBlk.typed === undefined || aBlk.typed === ab));
          } else if (Array.isArray(ab)) {
            const aBlk = globalThis.__rt._blk_get(ab);
            aOk = aBlk === undefined || (aBlk.es === 1 && aBlk.typed === undefined);
          }
          if (aOk) {
            if (ab === bb) {
              if (ao === bo) return 0;
              if (aU8) {
                for (let i = 0; i < count; i++) {
                  const d = ab[ao + i] - bb[bo + i];
                  if (d !== 0) return d;
                }
              } else {
                for (let i = 0; i < count; i++) {
                  const d = (ab[ao + i] & 255) - (bb[bo + i] & 255);
                  if (d !== 0) return d;
                }
              }
              return 0;
            }
            let bOk = false;
            if (bU8 || bb instanceof Int8Array) {
              const bBlk = globalThis.__rt._blk_get(bb);
              bOk = bBlk === undefined
                ? ((!_has_freed_ta || bb[globalThis.__rt._freed] !== true) && (!_has_retyped || bb[globalThis.__rt._retyped] !== true))
                : (bBlk.es === 1 && (bBlk.typed === undefined || bBlk.typed === bb));
            } else if (Array.isArray(bb)) {
              const bBlk = globalThis.__rt._blk_get(bb);
              bOk = bBlk === undefined || (bBlk.es === 1 && bBlk.typed === undefined);
            }
            if (bOk) {
              if (aU8 && bU8) {
                for (let i = 0; i < count; i++) {
                  const d = ab[ao + i] - bb[bo + i];
                  if (d !== 0) return d;
                }
              } else {
                for (let i = 0; i < count; i++) {
                  const d = (ab[ao + i] & 255) - (bb[bo + i] & 255);
                  if (d !== 0) return d;
                }
              }
              return 0;
            }
          }
        }
      } else if (sc !== undefined && b.$s === sc
          && ArrayBuffer.isView(ab) && !(ab instanceof DataView)
          && ArrayBuffer.isView(bb) && !(bb instanceof DataView)
          && ab.BYTES_PER_ELEMENT === sc && bb.BYTES_PER_ELEMENT === sc
          && (!_has_retyped || (ab[globalThis.__rt._retyped] !== true && bb[globalThis.__rt._retyped] !== true))
          && (!_has_freed_ta || (ab[globalThis.__rt._freed] !== true && bb[globalThis.__rt._freed] !== true))
          && (ao % sc) === 0 && (bo % sc) === 0 && (count % sc) === 0
          && ao + count <= ab.byteLength && bo + count <= bb.byteLength) {
        const xa = new Uint8Array(ab.buffer, ab.byteOffset + ao, count);
        const xb = new Uint8Array(bb.buffer, bb.byteOffset + bo, count);
        if (globalThis.__rt._is_le || sc === 1) {
          for (let i = 0; i < count; i++) {
            const d = xa[i] - xb[i];
            if (d !== 0) return d;
          }
          return 0;
        }
        for (let off = 0; off < count; off += sc) {
          for (let j = sc - 1; j >= 0; j--) {
            const d = xa[off + j] - xb[off + j];
            if (d !== 0) return d;
          }
        }
        return 0;
      }
    }
  }
  a = globalThis.__rt._bytes(a);
  b = globalThis.__rt._bytes(b);
  globalThis.__rt._scales(a, b, "compare_bytes");
  const x = globalThis.__rt._run(a, count, "compare_bytes");
  const y = globalThis.__rt._run(b, count, "compare_bytes");
  const scaled = a.$s !== undefined;
  const xStr = typeof x.off === "string", yStr = typeof y.off === "string";
  if (!xStr && !yStr) {
    const xView = ArrayBuffer.isView(x.buf) && !(x.buf instanceof DataView);
    const yView = ArrayBuffer.isView(y.buf) && !(y.buf instanceof DataView);
    if (xView && yView) {
      const xEs = x.buf.BYTES_PER_ELEMENT;
      const yEs = y.buf.BYTES_PER_ELEMENT;
      if (
        x.n * xEs === count &&
        y.n * yEs === count &&
        x.off >= 0 && y.off >= 0 &&
        x.off * xEs + count <= x.buf.byteLength &&
        y.off * yEs + count <= y.buf.byteLength
      ) {
        const xa = new Uint8Array(x.buf.buffer, x.buf.byteOffset + x.off * xEs, count);
        const xb = new Uint8Array(y.buf.buffer, y.buf.byteOffset + y.off * yEs, count);
        if (globalThis.__rt._is_le || (xEs === 1 && yEs === 1)) {
          for (let i = 0; i < count; i++) {
            const d = xa[i] - xb[i];
            if (d !== 0) return d;
          }
          return 0;
        }
        for (let i = 0; i < count; i++) {
          const xe = Math.floor(i / xEs) * xEs + (xEs - 1 - (i % xEs));
          const ye = Math.floor(i / yEs) * yEs + (yEs - 1 - (i % yEs));
          const d = xa[xe] - xb[ye];
          if (d !== 0) return d;
        }
        return 0;
      }
    } else if (scaled && (xView || yView)) {
      const vBuf = xView ? x.buf : y.buf;
      const vOff = xView ? x.off : y.off;
      const oBuf = xView ? y.buf : x.buf;
      const oOff = xView ? y.off : x.off;
      const es = vBuf.BYTES_PER_ELEMENT;
      if (
        x.n * es === count &&
        vOff >= 0 &&
        vOff * es + count <= vBuf.byteLength &&
        Array.isArray(oBuf)
      ) {
        const vb = new Uint8Array(vBuf.buffer, vBuf.byteOffset + vOff * es, count);
        const tmp = new vBuf.constructor(1);
        const tb = new Uint8Array(tmp.buffer);
        const le = globalThis.__rt._is_le || es === 1;
        let ok = true;
        for (let i = 0; i < x.n; i++) {
          const ov = oBuf[oOff + i];
          if (typeof ov !== "number" && typeof ov !== "bigint") {
            ok = false;
            break;
          }
          tmp[0] = ov;
          const base = i * es;
          if (le) {
            for (let j = 0; j < es; j++) {
              const d = xView ? vb[base + j] - tb[j] : tb[j] - vb[base + j];
              if (d !== 0) return d;
            }
          } else {
            for (let j = es - 1; j >= 0; j--) {
              const d = xView ? vb[base + j] - tb[j] : tb[j] - vb[base + j];
              if (d !== 0) return d;
            }
          }
        }
        if (ok) return 0;
      }
    }
  }
  const cmpVal = (l, r) => {
    if (l === r) {
      if (l === 0 && typeof l === "number") {
        return (Object.is(l, -0) ? 1 : 0) - (Object.is(r, -0) ? 1 : 0);
      }
      return 0;
    }
    if (typeof l === "number" && typeof r === "number" && Number.isNaN(l) && Number.isNaN(r)) {
      return 0;
    }
    if (l === null || r === null || typeof l !== "object" || typeof r !== "object") {
      return l < r ? -1 : 1;
    }
    const lArr = Array.isArray(l) || (ArrayBuffer.isView(l) && !(l instanceof DataView));
    const rArr = Array.isArray(r) || (ArrayBuffer.isView(r) && !(r instanceof DataView));
    if (lArr && rArr) {
      const n = l.length < r.length ? l.length : r.length;
      for (let j = 0; j < n; j++) {
        const d = cmpVal(l[j], r[j]);
        if (d !== 0) return d;
      }
      return l.length - r.length;
    }
    if ("$b" in l && "$b" in r) {
      if (l.$b === r.$b && l.$o === r.$o) return 0;
      return l.$o < r.$o ? -1 : 1;
    }
    const keys = Object.keys(l);
    for (let j = 0; j < keys.length; j++) {
      const k = keys[j];
      const d = cmpVal(l[k], r[k]);
      if (d !== 0) return d;
    }
    return 0;
  };
  for (let i = 0; i < x.n; i++) {
    const left = x.buf[xStr ? x.off : x.off + i];
    const right = y.buf[yStr ? y.off : y.off + i];
    if (scaled) {
      const d = cmpVal(left, right);
      if (d !== 0) return d;
    } else if (left !== right) {
      const d = (left & 255) - (right & 255);
      if (d !== 0) return d;
    }
  }
  return 0;
};

// strlen(p): C `strlen` for `core::ffi::CStr::from_ptr` (returns byte count up to first NUL).
globalThis.__rt.strlen = (p) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && typeof p === "number" && (p | 0) < 0) {
    return globalThis.__rt._w2.strlen(p);
  }
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p, 1);
  }
  if (p === null || typeof p !== "object" || p.$b === undefined) {
    throw __rt.abort_error(new Error("mires: `strlen` through a pointer that names no buffer"));
  }
  const b = p.$b;
  const o = p.$o;
  if (typeof o === "string") {
    const v = Object.prototype.hasOwnProperty.call(b, o) ? b[o] : undefined;
    if (v === undefined) {
      throw __rt.abort_error(new Error("mires: `strlen` read past end of buffer without finding NUL"));
    }
    if ((v & 255) === 0) return 0;
    throw __rt.abort_error(new Error("mires: `strlen` read past end of buffer without finding NUL"));
  }
  if (p.$s === undefined && p.$w === undefined && typeof o === "number") {
    const len = b.length;
    if (typeof len === "number" && o >= 0) {
      for (let i = o; i < len; i++) {
        if ((b[i] & 255) === 0) return i - o;
      }
      throw __rt.abort_error(new Error("mires: `strlen` read past end of buffer without finding NUL"));
    }
  }
  for (let i = 0; ; i++) {
    const v = p.$s !== undefined
      ? globalThis.__rt.read_byte({ $b: b, $o: o + i, $s: p.$s }, false)
      : globalThis.__rt.read_byte_at(b, o + i, false);
    if (v === undefined) {
      throw __rt.abort_error(new Error("mires: `strlen` read past end of buffer without finding NUL"));
    }
    if ((v & 255) === 0) return i;
  }
};

// ptr_bitop(op, p, mask, stride): single-threaded pointer bitwise & byte-offset
// arithmetic (`0 = and`, `1 = or`, `2 = xor`, `3 = nand`, `4 = byte_add`,
// `5 = byte_sub`) preserving allocation provenance on both World-2 linear
// integer pointers and World-1 aligned/scaled slots.
globalThis.__rt.ptr_bitop = (op, p, mask, stride) => {
  const apply = (a) => {
    if (op === 0) return (a & mask) >>> 0;
    if (op === 1) return (a | mask) >>> 0;
    if (op === 2) return (a ^ mask) >>> 0;
    if (op === 3) return (~(a & mask)) >>> 0;
    if (op === 4) return (a + mask) >>> 0;
    return (a - mask) >>> 0;
  };
  if (typeof p === "number") return apply(p >>> 0);
  if (p === undefined) {
    const a = globalThis.__rt._zst_addr;
    const m = apply(a);
    return m === a ? p : m;
  }
  const s = stride > 0 ? stride : 1;
  const a = globalThis.__rt.addr(p, s);
  const m = apply(a);
  const d = (m - a) | 0;
  if (d === 0) return p;
  if (p === null || typeof p !== "object" || p.$b === undefined) {
    p = globalThis.__rt.box(p);
  }
  if (typeof p.$b === "number") return m;
  if (globalThis.__rt._unscale_refuse_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const ur = globalThis.__rt._unscale_refuse_of.get(p.$b);
    if (ur !== undefined) {
      const noff = ur.off + p.$o * ur.size + d;
      if (ur.pv !== undefined && noff === ur.po) return ur.pv;
      if (noff % s === 0) {
        if (ur.isBv && globalThis.__rt._bv !== null) {
          const bv = globalThis.__rt._bv.get_bv(ur.buf);
          if (bv !== undefined && bv.key !== undefined) {
            if (noff === 0) {
              if (bv.pr !== undefined) return { $b: bv.buf, $o: bv.key, $pr: bv.pr, $ps: bv.ps };
              const out = { $b: bv.buf, $o: bv.key };
              if (bv.bo !== undefined) out.$bo = bv.bo;
              if (bv.ps !== undefined) out.$ps = bv.ps;
              return out;
            }
          } else {
            const baseBuf = globalThis.__rt._bv.unwrap_buf(ur.buf);
            return { $b: baseBuf, $o: noff / s };
          }
        } else {
          return { $b: ur.buf, $o: noff / s };
        }
      }
      return {
        $b: globalThis.__rt._unscale_refuse_view(
          ur.buf,
          noff,
          s,
          ur.origScale,
          ur.isBv,
          ur.msg !== undefined ? ur.msg : "mires: byte offset " + noff + " is not a multiple of " + s + ", so it does not name an element",
          ur.pv,
          ur.po,
        ),
        $o: 0,
      };
    }
  }
  if (p.$s !== undefined) {
    const noff = p.$o + d;
    if (p.$pv === undefined && noff % p.$s === 0) {
      return { $b: p.$b, $o: noff / p.$s };
    }
    if (p.$pv === undefined && s === p.$s) {
      return {
        $b: globalThis.__rt._unscale_refuse_view(
          p.$b,
          noff,
          s,
          p.$s,
          false,
          "mires: byte offset " + noff + " is not a multiple of " + s + ", so it does not name an element",
        ),
        $o: 0,
      };
    }
    const next = { $b: p.$b, $o: noff, $s: p.$s };
    if (p.$pv !== undefined) {
      next.$pv = p.$pv;
      next.$po = p.$po;
    }
    return next;
  }
  if (typeof p.$o === "number") {
    if (d % s === 0) return { $b: p.$b, $o: p.$o + d / s };
    const noff = p.$o * s + d;
    return {
      $b: globalThis.__rt._unscale_refuse_view(
        p.$b,
        noff,
        s,
        s,
        false,
        "mires: byte offset " + noff + " is not a multiple of " + s + ", so it does not name an element",
      ),
      $o: 0,
    };
  }
  return m;
};

// ptr_mask(p, mask, stride): `core::intrinsics::ptr_mask` preserving provenance.
globalThis.__rt.ptr_mask = (p, mask, stride) => globalThis.__rt.ptr_bitop(0, p, mask, stride);


// read_array(p, n): the `n` elements at `p` as a JavaScript array, which is
// what a read through a window slot (`*const [E; N]`) produces.
//
// A window slot spans `n` consecutive elements of its buffer, so the array is
// the window copied out; a plain slot names one place, which for an array
// pointee already holds the whole array. Copying is right for both: `*p` on an
// array pointee is a read of the value, and the projections that write through
// the pointer never come here -- they index the buffer directly.
globalThis.__rt.read_array = (p, n) => {
  if (p === null || typeof p !== "object") {
    throw __rt.abort_error(new Error("mires: cannot read through this pointer"));
  }
  let buf, o;
  if (p.$w === undefined) {
    const held = p.$b[p.$o];
    if (globalThis.__rt._element_view_of !== null && held !== null && typeof held === "object") {
      const ev = globalThis.__rt._element_view_of.get(held);
      if (ev !== undefined) {
        buf = ev.buf;
        o = ev.off;
      }
    }
    if (buf === undefined && (Array.isArray(held) || ArrayBuffer.isView(held)) && held.length === n) {
      return held;
    }
  }
  if (buf === undefined) {
    if (p.$w !== undefined && globalThis.__rt._split_of !== null && typeof p.$o === "number") {
      const blk = globalThis.__rt._blk_get(p.$b);
      if (blk !== undefined && blk.split !== undefined && p.$o >= blk.split.pad && p.$o < blk.split.end) {
        const sp = blk.split;
        const out = new Array(n).fill(0);
        if ((p.$o - sp.pad) % sp.es === 0) {
          out[0] = { $se: sp.buf[(p.$o - sp.pad) / sp.es] };
        }
        return out;
      }
    }
    if (globalThis.__rt._region_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
      const rBlk = globalThis.__rt._heap_block(p.$b);
      if (rBlk !== undefined && rBlk.typed !== undefined && p.$b !== rBlk.typed && rBlk.hdr === undefined) {
        const rb = globalThis.__rt._region_byte(rBlk, p.$o, n, false);
        if (rb !== undefined) {
          buf = rb.buf;
          o = p.$o - rb.byteBase;
        }
      }
    }
    if (buf === undefined) {
      buf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.raw_buf(p.$b) : p.$b;
      o = p.$o;
    }
    if (globalThis.__rt._element_view_of !== null && buf !== null && typeof buf === "object") {
      const ev = globalThis.__rt._element_view_of.get(buf);
      if (ev !== undefined && o >= 0 && o + n <= ev.n) {
        buf = ev.buf;
        o += ev.off;
      }
    }
  }
  if (buf != null && o >= 0 && o + n <= buf.length) {
    if (n === 0) return [];
    if (n === 1) return [buf[o]];
    if (n === 2) return [buf[o], buf[o + 1]];
    if (n === 3) return [buf[o], buf[o + 1], buf[o + 2]];
    if (n === 4) return [buf[o], buf[o + 1], buf[o + 2], buf[o + 3]];
    if (ArrayBuffer.isView(buf) && !(buf instanceof DataView)) return buf.slice(o, o + n);
    if (Array.isArray(buf)) return buf.slice(o, o + n);
  }
  return Array.prototype.slice.call(buf, o, o + n);
};

// array_ref(p, n): the array object a `&[E; N]` or `&mut [E; N]` is, where the
// pointer it is taken from may name the array or may name its elements.
//
// A reference to an aggregate is the aggregate's own JavaScript object, so this
// has to hand back something that IS an array and that ALIASES what the pointer
// names. Which of those two the record is cannot be read off the type, so it is
// asked here, the same way `unwindow` asks it:
//
//   * a plain slot holds the whole array as its one element, so that element is
//     the answer. A place a write is about to put an array in -- a fresh heap
//     block, which is what `Box::new([1, 2, 3])` allocates -- has nothing there
//     yet, and handing back what is there is still right: the write reaches the
//     place through the pointer, not through this.
//   * a window slot (`as *const [E; N]` over a longer buffer) and a slice record
//     that a `try_into` left its `len` on both name `n` consecutive elements of
//     somebody else's buffer. There is no array object there to hand back, so one
//     is made whose `n` elements are accessors onto those places: it is a real
//     array (`Array.isArray`, `length`, indexing, spreading), and a write through
//     it is seen by every alias of the buffer, which a copy would not be.
globalThis.__rt.array_ref = (p, n, es) => {
  if (p === null || typeof p !== "object") {
    throw __rt.abort_error(new Error("mires: this pointer does not name an array"));
  }
  if (p.$w === undefined) {
    const held = p.$b === undefined ? undefined : p.$b[p.$o];
    if (held === undefined || ((Array.isArray(held) || ArrayBuffer.isView(held)) && held.length === n)) {
      if (es !== undefined && globalThis.__rt._element_view_of !== null && held !== null && typeof held === "object") {
        const ev = globalThis.__rt._element_view_of.get(held);
        if (ev !== undefined && ev.es === undefined) ev.es = es;
      }
      if (
        held !== null && typeof held === "object" &&
        globalThis.__rt._boxes !== null &&
        p.$b !== null && typeof p.$b === "object" &&
        typeof p.$o === "number" &&
        !(_has_boxed && globalThis.__rt._boxed.has(p.$b))
      ) {
        const totalEs = es !== undefined ? n * es : undefined;
        const cur = globalThis.__rt._boxes.get(held);
        if (cur === undefined || cur.$b[cur.$o] !== held) {
          globalThis.__rt._boxes.set(
            held,
            totalEs !== undefined && totalEs > 1 ? { $b: p.$b, $o: p.$o, $es: totalEs } : { $b: p.$b, $o: p.$o },
          );
        } else if (
          cur.$b === p.$b && cur.$o === p.$o &&
          cur.$es === undefined && cur.$s === undefined &&
          totalEs !== undefined && totalEs > 1
        ) {
          globalThis.__rt._boxes.set(held, { $b: p.$b, $o: p.$o, $es: totalEs });
        }
      }
      return held;
    }
  }
  if (globalThis.__rt._region_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const rBlk = globalThis.__rt._heap_block(p.$b);
    if (rBlk !== undefined && rBlk.typed !== undefined && p.$b !== rBlk.typed && rBlk.hdr === undefined) {
      const rb = globalThis.__rt._region_byte(rBlk, p.$o, n, false);
      if (rb !== undefined) {
        return globalThis.__rt._element_view(rb.buf, p.$o - rb.byteBase, n, es);
      }
    }
  }
  const buf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.raw_buf(p.$b) : p.$b;
  return globalThis.__rt._element_view(buf, p.$o, n, es);
};

// Fast zero-alloc parser for canonical non-negative JS array index strings.
// Returns the integer index in [0, 4294967294], or -1 for any other string.
globalThis.__rt._parse_idx = (s) => {
  const len = s.length;
  if (len === 0) return -1;
  const c0 = s.charCodeAt(0) - 48;
  if (c0 < 0 || c0 > 9) return -1;
  if (len === 1) return c0;
  if (c0 === 0 || len > 10) return -1;
  let val = c0;
  for (let i = 1; i < len; i++) {
    const c = s.charCodeAt(i) - 48;
    if (c < 0 || c > 9) return -1;
    val = val * 10 + c;
  }
  return val <= 4294967294 ? val : -1;
};

// The element views built so far, keyed by buffer and then by offset and length,
// so that two references to the same `n` elements are the same object and pointer
// identity holds across them.
globalThis.__rt._views = null;
globalThis.__rt._element_view_of = null;

// _element_view(buf, off, n, es, noAlias): an array view aliasing `buf[off .. off + n]`.
// Container proxies (`chunk_slice`, `pod_byte_array_view`, `pod_elem_array_view`) pass
// `noAlias = true` so a full-span element view does not return `buf` itself and cause
// `_track_elem` to register a cyclic `_boxes` entry `buf -> proxy -> buf`.
globalThis.__rt._element_view = (buf, off, n, es, noAlias) => {
  if (buf === null || typeof buf !== "object") {
    throw __rt.abort_error(new Error("mires: this pointer names no buffer to take an array out of"));
  }
  if (globalThis.__rt._element_view_of !== null) {
    const outer = globalThis.__rt._element_view_of.get(buf);
    if (outer !== undefined) {
      buf = outer.buf;
      off += outer.off;
      if (es === undefined) es = outer.es;
    }
  }
  // The buffer already is that array, which is the common case: a window over the
  // whole of what it was cast from.
  if (!noAlias && off === 0 && buf.length === n && (Array.isArray(buf) || ArrayBuffer.isView(buf))) return buf;

  if (globalThis.__rt._views === null) globalThis.__rt._views = new WeakMap();
  if (globalThis.__rt._element_view_of === null) globalThis.__rt._element_view_of = new WeakMap();
  let views = globalThis.__rt._views.get(buf);
  if (views === undefined) {
    views = new Map();
    globalThis.__rt._views.set(buf, views);
  }
  const key = off >= 0 && n < 65536 ? off * 65536 + n : off + ":" + n;
  const found = views.get(key);
  if (found !== undefined) {
    if (es !== undefined) {
      const foundEv = globalThis.__rt._element_view_of.get(found);
      if (foundEv !== undefined && foundEv.es === undefined) foundEv.es = es;
    }
    return found;
  }

  let view;
  if (ArrayBuffer.isView(buf) && !(buf instanceof DataView) && off >= 0 && off + n <= buf.length) {
    view = _tag_view(buf.subarray(off, off + n));
    globalThis.__rt._element_view_of.set(view, {
      buf,
      off,
      n,
      es: es !== undefined ? es : buf.BYTES_PER_ELEMENT,
    });
    views.set(key, view);
    return view;
  }
  if (n >= 4) {
    const parseIdx = globalThis.__rt._parse_idx;
    const vs = globalThis.__rt._view_sym;
    _has_views = true;
    view = new Proxy([], {
      get(t, prop, receiver) {
        if (prop === vs) return 1;
        if (prop === "length") return n;
        if (typeof prop === "string") {
          const idx = parseIdx(prop);
          if (idx >= 0 && idx < n) return buf[off + idx];
        }
        return Reflect.get(t, prop, receiver);
      },
      set(t, prop, value, receiver) {
        if (typeof prop === "string") {
          const idx = parseIdx(prop);
          if (idx >= 0 && idx < n) {
            _ev_store_elem(buf, off + idx, value);
            return true;
          }
        }
        return Reflect.set(t, prop, value, receiver);
      },
      has(t, prop) {
        if (typeof prop === "string") {
          const idx = parseIdx(prop);
          if (idx >= 0 && idx < n) return true;
        }
        return Reflect.has(t, prop);
      },
      ownKeys() {
        const keys = new Array(n + 1);
        for (let i = 0; i < n; i++) keys[i] = String(i);
        keys[n] = "length";
        return keys;
      },
      getOwnPropertyDescriptor(t, prop) {
        if (prop === "length") {
          return { value: n, writable: true, enumerable: false, configurable: false };
        }
        if (typeof prop === "string") {
          const idx = parseIdx(prop);
          if (idx >= 0 && idx < n) {
            return { value: buf[off + idx], writable: true, enumerable: true, configurable: true };
          }
        }
        return Reflect.getOwnPropertyDescriptor(t, prop);
      },
    });
  } else {
    view = _tag_view(new Array(n));
    for (let i = 0; i < n; i++) {
      Object.defineProperty(view, i, {
        get: () => buf[off + i],
        set: (value) => {
          _ev_store_elem(buf, off + i, value);
        },
        enumerable: true,
        configurable: true,
      });
    }
  }
  globalThis.__rt._element_view_of.set(view, {
    buf,
    off,
    n,
    es,
    set: (values) => _ev_write_slice(buf, off, n, values),
  });
  views.set(key, view);
  return view;
};
function _ev_store_elem(buf, at, val) {
  const prev = buf[at];
  buf[at] = val;
  if (val !== null && typeof val === "object" && globalThis.__rt._boxes !== null) {
    const existing = globalThis.__rt._boxes.get(val);
    if (existing !== undefined && existing.$b === buf) {
      globalThis.__rt._boxes.set(val, existing.$es !== undefined ? { $b: buf, $o: at, $es: existing.$es } : { $b: buf, $o: at });
    } else if (existing === undefined) {
      const prevBox = prev !== null && typeof prev === "object" ? globalThis.__rt._boxes.get(prev) : undefined;
      if (prevBox !== undefined && prevBox.$b === buf) {
        globalThis.__rt._boxes.set(val, prevBox.$es !== undefined ? { $b: buf, $o: at, $es: prevBox.$es } : { $b: buf, $o: at });
      } else {
        const blk = globalThis.__rt._blk_get(buf);
        if (blk !== undefined && blk.cl !== undefined) {
          globalThis.__rt._boxes.set(val, blk.es > 1 ? { $b: buf, $o: at, $es: blk.es } : { $b: buf, $o: at });
        }
      }
    }
  }
}
function _ev_write_slice(buf, at, n, value) {
  const ev = globalThis.__rt._element_view_of !== null && value !== null && typeof value === "object"
    ? globalThis.__rt._element_view_of.get(value)
    : undefined;
  if (ev !== undefined && ev.buf === buf && at > ev.off) {
    for (let k = n - 1; k >= 0; k--) _ev_store_elem(buf, at + k, value[k]);
  } else {
    for (let k = 0; k < n; k++) _ev_store_elem(buf, at + k, value[k]);
  }
}

// Compile-time knob folded to `false` by `mires-runtime` when whole-program
// analysis proves no indirect non-plain `write_array` call can occur.
globalThis.__rt._wa_has_indirect = true;

// write_array(p, values): stores `values` element by element at `p`, the write
// half of read_array. Element by element, never a rebind: the elements live in
// somebody else's buffer and every alias of it has to see the new contents.
globalThis.__rt.write_array = (p, values, indirect, plain) => {
  if (p === null || typeof p !== "object") {
    throw __rt.abort_error(new Error("mires: cannot write through this pointer"));
  }
  if (p.$w === undefined) {
    const old = typeof p.$o === "string" && !Object.prototype.hasOwnProperty.call(p.$b, p.$o)
      ? undefined
      : p.$b[p.$o];
    if (ArrayBuffer.isView(old)) {
      old.set(values);
      return;
    }
    if (Array.isArray(old)) {
      if (globalThis.__rt._element_view_of !== null) {
        const ev = globalThis.__rt._element_view_of.get(old);
        if (ev !== undefined) {
          if (ev.set !== undefined) {
            ev.set(values);
          } else {
            for (let i = 0; i < ev.n; i++) ev.buf[ev.off + i] = values[i];
          }
          return;
        }
      }
      const n = values.length;
      old.length = n;
      for (let i = 0; i < n; i++) old[i] = values[i];
      return;
    }
    globalThis.__rt._set_prop(p.$b, p.$o, values);
    return;
  }
  if (p.$w === 0 || values === undefined) return;
  if (globalThis.__rt._split_of !== null && typeof p.$o === "number") {
    const blk = globalThis.__rt._blk_get(p.$b);
    if (blk !== undefined && blk.split !== undefined && p.$o >= blk.split.pad && p.$o < blk.split.end) {
      const sp = blk.split;
      if (
        (p.$o - sp.pad) % sp.es === 0 &&
        values.length > 0 &&
        values[0] !== null &&
        typeof values[0] === "object" &&
        "$se" in values[0]
      ) {
        sp.buf[(p.$o - sp.pad) / sp.es] = values[0].$se;
      }
      return;
    }
  }
  let buf;
  let wOff = p.$o;
  if (globalThis.__rt._rg !== null && _has_typed_blocks && p.$b !== null && typeof p.$b === "object" && typeof wOff === "number") {
    const rBlk = globalThis.__rt._heap_block(p.$b);
    if (rBlk !== undefined && rBlk.typed !== undefined && p.$b !== rBlk.typed && rBlk.hdr === undefined) {
      const rb = globalThis.__rt._region_byte(rBlk, wOff, values.length, true);
      if (rb !== undefined) {
        buf = rb.buf;
        wOff -= rb.byteBase;
      }
    }
  }
  if (buf === undefined) {
    buf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.raw_buf(p.$b) : p.$b;
  }
  if (globalThis.__rt._wa_has_indirect && indirect && !plain) {
    const put = globalThis.__rt._put;
    const heap = globalThis.__rt._boxes !== null && globalThis.__rt._blk_get(buf) !== undefined;
    for (let i = 0; i < values.length; i++) put(buf, wOff + i, values[i], heap);
    return;
  }
  if (
    ArrayBuffer.isView(buf) &&
    !(buf instanceof DataView) &&
    typeof wOff === "number" &&
    wOff >= 0 &&
    wOff + values.length <= buf.length
  ) {
    buf.set(values, wOff);
    return;
  }
  for (let i = 0; i < values.length; i++) buf[wOff + i] = values[i];
};

// unref(p): the raw pointer a reference denotes, where the type does not say
// which form that reference has.
//
// The data half of a `&dyn Trait` is the reference to a concrete value whose type
// is gone: an object for an aggregate, a slot for everything else. A cast of the
// trait object to a thin pointer has to produce the raw pointer either way, so
// the record is asked. An object goes through `box`, which for one that lives in
// a heap block hands back the place it lives in -- that is what lets a
// `Box<dyn Trait>` be freed.
globalThis.__rt.unref = (p) => {
  if (p === null || typeof p !== "object") return p;
  if ("$p" in p) return p;
  if (!("$b" in p)) {
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(p);
      if (ev !== undefined) return { $b: ev.buf, $o: ev.off, $w: ev.n };
    }
    if (
      (Array.isArray(p) || ArrayBuffer.isView(p)) &&
      globalThis.__rt._blocks !== null &&
      globalThis.__rt._blk_get(p) !== undefined
    ) {
      return { $b: p, $o: 0, $w: p.length };
    }
    p = globalThis.__rt.box(p);
  }
  if (typeof p.$o === "string" || p.$f === 1) {
    return { $b: globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps), $o: 0 };
  }
  return p;
};

// unwindow_slice(p, len): the fat slice a `&[E; N] -> &[E]` coercion of a *raw*
// pointer produces.
//
// Where the elements live is a property of the record, not of the type, so it is
// asked here for the same reason `unwindow` asks it: a plain slot holds the whole
// array as its one element, a window slot already spans them, and a `Box<[E; N]>`
// is a heap block keyed to `E`, which is the second shape.
globalThis.__rt.unwindow_slice = (p, len) => {
  if (p === undefined || p === null) {
    return globalThis.__rt.slice_from_parts(p === null ? 0 : p, len);
  }
  if (typeof p === "number") return globalThis.__rt.slice_from_parts(p, len);
  if (len === 0 && p !== null && typeof p === "object" && p.$s !== undefined) {
    return globalThis.__rt.slice_from_parts(p, 0);
  }
  const q = globalThis.__rt.unwindow(p, len);
  if (
    typeof q === "number" ||
    (q !== null &&
      typeof q === "object" &&
      (q.$s !== undefined ||
        typeof q.$o === "string" ||
        q.$f === 1 ||
        q.$bo !== undefined))
  ) {
    return globalThis.__rt.slice_from_parts(q, len);
  }
  return { $b: q.$b, $o: q.$o, $l: len };
};

// chunk_slice(p, len, width): `from_raw_parts` where the element of the slice
// is itself an array -- `as_chunks::<width>()`, and the tail of `align_to`.
//
// A plain slot names a whole array, even an uninitialized slot in a fixed
// [MaybeUninit<[E; N]>; M]. A window instead spans `width` consecutive elements
// of flat storage. Raw heap storage can also be flat before its first write.
globalThis.__rt._chunk_views = null;
globalThis.__rt._chunk_view_of = null;

globalThis.__rt.chunk_slice = (p, len, width, elemSize) => {
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p);
  }
  if (
    len === 0 &&
    (typeof p === "number" ||
      (p !== null && typeof p === "object" && typeof p.$b === "number" && p.$pr === undefined))
  ) {
    return globalThis.__rt.slice_from_parts(p, 0);
  }
  if (p === null || typeof p !== "object" || p.$b === undefined) {
    throw __rt.abort_error(new Error("mires: `as_chunks` through a pointer that names no buffer"));
  }
  if (typeof p.$o === "string" || p.$f === 1) {
    p = { $b: globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps), $o: 0 };
  }
  if (elemSize !== undefined && elemSize > 1 && width > 0 && typeof p.$o === "number") {
    const chunkBytes = elemSize * width;
    if (p.$s !== undefined) {
      if (p.$s === elemSize && p.$o % elemSize === 0) {
        p = { $b: p.$b, $o: p.$o / elemSize, $w: width };
      } else if (p.$s === chunkBytes && p.$o % chunkBytes === 0) {
        p = { $b: p.$b, $o: p.$o / chunkBytes };
      }
    } else if (_has_byte_views && p.$b !== null && typeof p.$b === "object") {
      const bv = globalThis.__rt._byte_view_of.get(p.$b);
      if (bv !== undefined && bv.key === undefined) {
        if (bv.size === elemSize && p.$o % elemSize === 0) {
          p = { $b: bv.buf, $o: p.$o / elemSize, $w: width };
        } else if (bv.size === chunkBytes && p.$o % chunkBytes === 0) {
          p = { $b: bv.buf, $o: p.$o / chunkBytes };
        }
      }
    }
  }
  if (p.$w === undefined && (len === 0 || Array.isArray(p.$b[p.$o]) || ArrayBuffer.isView(p.$b[p.$o]))) {
    return { $b: p.$b, $o: p.$o, $l: len };
  }
  if (p.$s === undefined && width > 0 && (p.$w === width || p.$w === undefined)) {
    let srcBuf;
    let baseOff = p.$o;
    if (globalThis.__rt._rg !== null && _has_typed_blocks && p.$b !== null && typeof p.$b === "object" && typeof baseOff === "number") {
      const rBlk = globalThis.__rt._heap_block(p.$b);
      if (rBlk !== undefined && rBlk.typed !== undefined && p.$b !== rBlk.typed && rBlk.hdr === undefined) {
        const rb = globalThis.__rt._region_byte(rBlk, baseOff, len * width, len > 0);
        if (rb !== undefined) {
          srcBuf = rb.buf;
          baseOff -= rb.byteBase;
        }
      }
    }
    if (srcBuf === undefined) {
      srcBuf = globalThis.__rt._bv !== null ? globalThis.__rt._bv.raw_buf(p.$b) : p.$b;
    }
    if (globalThis.__rt._flatten_view_of !== null && srcBuf !== null && typeof srcBuf === "object") {
      const fv = globalThis.__rt._flatten_view_of.get(srcBuf);
      if (fv !== undefined && fv.n === width && typeof baseOff === "number" && baseOff >= 0 && baseOff % width === 0) {
        const off = baseOff / width;
        if (off + len <= fv.buf.length) {
          return { $b: fv.buf, $o: off, $l: len };
        }
      }
    }
    if (globalThis.__rt._element_view_of !== null && srcBuf !== null && typeof srcBuf === "object") {
      const ev = globalThis.__rt._element_view_of.get(srcBuf);
      if (ev !== undefined && typeof baseOff === "number") {
        srcBuf = ev.buf;
        baseOff += ev.off;
      }
    }
    if (srcBuf !== null && typeof srcBuf === "object" && srcBuf[globalThis.__rt._freed] === true) {
      throw __rt.abort_error(new Error("mires: this pointer names a heap block that has been freed"));
    }
    const isTyped = ArrayBuffer.isView(srcBuf) && !(srcBuf instanceof DataView);
    const isArr = !isTyped && Array.isArray(srcBuf);
    const srcBlk = isArr ? globalThis.__rt._blk_get(srcBuf) : undefined;
    // Resolve the allocation before deciding whether an empty slot holds a
    // whole array. A retyped block with aggregate clone glue has element slots,
    // while a view into spare raw heap capacity still has flat storage.
    if (p.$w === undefined && isArr &&
        (srcBlk === undefined || (srcBlk.typed === srcBuf && srcBlk.cl !== undefined)) &&
        Number.isInteger(p.$o) && p.$o >= 0 && p.$o + len <= p.$b.length &&
        p.$b[p.$o] === undefined) {
      return { $b: p.$b, $o: p.$o, $l: len };
    }
    const arrValid = isArr && (srcBlk === undefined || srcBlk.typed === undefined || srcBlk.typed === srcBuf);
    if ((isTyped || arrValid) && typeof baseOff === "number" && baseOff >= 0 && baseOff + len * width <= srcBuf.length) {
      if (len === 0 && !isTyped && srcBuf.length === 0) {
        return { $b: srcBuf, $o: baseOff, $l: 0 };
      }
      if (globalThis.__rt._chunk_views === null) globalThis.__rt._chunk_views = new WeakMap();
      if (globalThis.__rt._chunk_view_of === null) globalThis.__rt._chunk_view_of = new WeakMap();
      let byKey = globalThis.__rt._chunk_views.get(srcBuf);
      if (byKey === undefined) {
        byKey = new Map();
        globalThis.__rt._chunk_views.set(srcBuf, byKey);
      }
      const key = width < 65536 ? baseOff * 65536 + width : baseOff + ":" + width;
      let view = byKey.get(key);
      if (view === undefined) {
        const parseIdx = globalThis.__rt._parse_idx;
        const vs = globalThis.__rt._view_sym;
        _has_views = true;
        if (isTyped) {
          const elemCache = new Map();
          const es = srcBuf.BYTES_PER_ELEMENT;
          view = new Proxy([], {
            get(_t, prop, receiver) {
              if (prop === vs) return 1;
              if (prop === "length") return Math.floor(Math.max(0, srcBuf.length - baseOff) / width);
              if (typeof prop === "string") {
                const idx = parseIdx(prop);
                if (idx >= 0) {
                  let sub = elemCache.get(idx);
                  if (sub === undefined) {
                    const at = baseOff + idx * width;
                    sub = _tag_view(srcBuf.subarray(at, at + width));
                    if (globalThis.__rt._element_view_of === null) {
                      globalThis.__rt._element_view_of = new WeakMap();
                    }
                    globalThis.__rt._element_view_of.set(sub, { buf: srcBuf, off: at, n: width, es });
                    elemCache.set(idx, sub);
                  }
                  return sub;
                }
              }
              return Reflect.get(_t, prop, receiver);
            },
            set(_t, prop, value, receiver) {
              if (typeof prop === "string") {
                const idx = parseIdx(prop);
                if (idx >= 0) {
                  srcBuf.set(value, baseOff + idx * width);
                  return true;
                }
              }
              return Reflect.set(_t, prop, value, receiver);
            },
            has(_t, prop) {
              if (typeof prop === "string") {
                const idx = parseIdx(prop);
                if (idx >= 0) {
                  return baseOff + (idx + 1) * width <= srcBuf.length;
                }
              }
              return Reflect.has(_t, prop);
            },
          });
          globalThis.__rt._chunk_view_of.set(view, { buf: srcBuf, off: baseOff, width, es });
        } else {
          const elemEs = srcBlk !== undefined && srcBlk.es > 0 ? srcBlk.es : undefined;
          view = new Proxy([], {
            get(_t, prop, receiver) {
              if (prop === vs) return 1;
              if (prop === "length") return Math.floor(Math.max(0, srcBuf.length - baseOff) / width);
              if (typeof prop === "string") {
                const idx = parseIdx(prop);
                if (idx >= 0) {
                  return globalThis.__rt._element_view(srcBuf, baseOff + idx * width, width, elemEs, true);
                }
              }
              return Reflect.get(_t, prop, receiver);
            },
            set(_t, prop, value, receiver) {
              if (typeof prop === "string") {
                const idx = parseIdx(prop);
                if (idx >= 0) {
                  _ev_write_slice(srcBuf, baseOff + idx * width, width, value);
                  return true;
                }
              }
              return Reflect.set(_t, prop, value, receiver);
            },
            has(_t, prop) {
              if (typeof prop === "string") {
                const idx = parseIdx(prop);
                if (idx >= 0) {
                  return baseOff + (idx + 1) * width <= srcBuf.length;
                }
              }
              return Reflect.has(_t, prop);
            },
          });
          globalThis.__rt._chunk_view_of.set(view, elemEs !== undefined ? { buf: srcBuf, off: baseOff, width, es: elemEs } : { buf: srcBuf, off: baseOff, width });
        }
        byKey.set(key, view);
      }
      return { $b: view, $o: 0, $l: len };
    }
  }
  throw __rt.abort_error(new Error(
    "mires: this buffer holds no [E; " + width +
      "] elements, so it cannot be read at chunk granularity",
  ));
};

// Offset-0 direct-field chain recorded when an indirect aggregate is type-erased to `*const ()` /
// `*mut ()`, enabling `Bytes::from_owner`-style `owned.cast::<AtomicUsize>()` recovery without
// changing the erased object identity (`Box<Owned<T>>::from_raw` still recovers the full struct).
// Lazily initialized to a Symbol-backed store (with WeakMap fallback for non-extensible keys) so
// bundles that never call `note_prefix` still prune `_offset0_of` completely.
globalThis.__rt._offset0_of = null;
globalThis.__rt.note_prefix = (obj, chain) => {
  "use strict";
  if (obj !== null && typeof obj === "object") {
    let store = globalThis.__rt._offset0_of;
    if (store === null) {
      const _sym = Symbol("mires.offset0");
      const _has = Object.prototype.hasOwnProperty;
      const _desc = globalThis.__rt._fast_sym
        ? null
        : { value: undefined, writable: true, configurable: true };
      let _fb = null;
      store = {
        get: (k) => {
          if (k === null || typeof k !== "object") return undefined;
          if (_fb !== null) {
            const fv = _fb.get(k);
            if (fv !== undefined) return fv;
          }
          const v = k[_sym];
          if (v !== undefined && _has.call(k, _sym)) return v;
          return undefined;
        },
        set: (k, v) => {
          if (globalThis.__rt._fast_sym) {
            try {
              k[_sym] = v;
              if (_fb !== null) _fb.delete(k);
              return;
            } catch (_) {}
          } else {
            const cur = k[_sym];
            if (cur !== undefined && _has.call(k, _sym)) {
              if (cur === v && (_fb === null || !_fb.has(k))) return;
              try {
                k[_sym] = v;
                if (_fb !== null) _fb.delete(k);
                return;
              } catch (_) {}
            } else {
              try {
                _desc.value = v;
                Object.defineProperty(k, _sym, _desc);
                _desc.value = undefined;
                return;
              } catch (_) {
                _desc.value = undefined;
              }
            }
          }
          if (_fb === null) _fb = new WeakMap();
          _fb.set(k, v);
        },
      };
      globalThis.__rt._offset0_of = store;
    }
    store.set(obj, chain);
  }
  return obj;
};

// Casting to *const () erases the element type. Preserve the stride so a
// later address calculation still measures byte distances, and leave the
// original slot usable through the typed reference expected by core::fmt.
globalThis.__rt.erase = (p, size, kind) => {
  if (p === null || typeof p !== "object") return p;
  if (p.$s !== undefined || p.$es !== undefined || p.$b === undefined) return p;
  const out = kind === undefined
    ? { $b: p.$b, $o: p.$o, $es: size }
    : { $b: p.$b, $o: p.$o, $es: size, $sk: kind };
  if (p.$pr !== undefined) {
    out.$pr = p.$pr;
    out.$ps = p.$ps;
  } else if (p.$ps !== undefined) {
    out.$ps = p.$ps;
  }
  if (p.$bo !== undefined) {
    out.$bo = p.$bo;
  }
  if (p.$pv !== undefined) {
    out.$pv = p.$pv;
    out.$po = p.$po;
  }
  if (p.$f !== undefined) {
    out.$f = p.$f;
  }
  return out;
};

// erase_indirect(p, size): `p as *const ()` for a raw pointer to a sized indirect aggregate.
// Unlike `raw_to_ref` (`&*p`), casting a raw pointer to `*const ()` does not dereference it:
// null (`0`/`null`), dangling addresses (`4`/`8`, e.g. empty `Vec::as_mut_ptr()` under
// `-Cdebug-assertions=on` in `NonNull::new_unchecked::precondition_check`), scaled/windowed slots,
// and slots pointing to uninitialized or one-past-the-end elements (`p.$b[p.$o] === undefined`)
// must stay valid pointers (preserving `$es` via `erase` when `size > 1`) instead of throwing or
// turning into `undefined`. Live initialized aggregate elements unwrap to their object reference
// so `core::fmt` and `note_prefix` see the aggregate object, recording `_boxes` so `addr`,
// `ptr_eq`, and `thin` recover the original slot.
globalThis.__rt.erase_indirect = (p, size) => {
  if (
    p !== null &&
    typeof p === "object" &&
    p.$b !== null &&
    typeof p.$b === "object" &&
    p.$s === undefined &&
    p.$w === undefined &&
    (globalThis.__rt._unscale_refuse_of === null || !globalThis.__rt._unscale_refuse_of.has(p.$b)) &&
    (globalThis.__rt._pod_view_of === null || !globalThis.__rt._pod_view_of.has(p.$b))
  ) {
    const v = p.$b[p.$o];
    if (v !== null && typeof v === "object") {
      if (globalThis.__rt._boxes !== null) {
        const cur = globalThis.__rt._boxes.get(v);
        if (cur === undefined || cur.$b[cur.$o] !== v) {
          const slot = size !== undefined && size > 1
            ? globalThis.__rt.erase(p, size)
            : p;
          globalThis.__rt._boxes.set(v, slot);
        } else if (
          cur.$b === p.$b &&
          cur.$o === p.$o &&
          cur.$s === undefined &&
          ((size !== undefined && size > 1 && cur.$es === undefined) ||
            (p.$bo !== undefined && cur.$bo === undefined))
        ) {
          globalThis.__rt._boxes.set(v, size !== undefined && size > 1 ? globalThis.__rt.erase(p, size) : p);
        }
      }
      return v;
    }
  }
  return size !== undefined && size > 1 ? globalThis.__rt.erase(p, size) : p;
};

// erase_array(p, n, es, totalSize): `p as *const ()` for a raw pointer to an indirect `[E; N]`.
// Keeps null, dangling, scaled, and uninitialized slots intact instead of throwing in `array_ref`.
let _erased_arr_es = null;
globalThis.__rt.erase_array = (p, n, es, totalSize) => {
  if (
    p !== null &&
    typeof p === "object" &&
    p.$b !== null &&
    typeof p.$b === "object" &&
    p.$s === undefined &&
    (globalThis.__rt._unscale_refuse_of === null || !globalThis.__rt._unscale_refuse_of.has(p.$b)) &&
    (p.$w !== undefined || p.$b[p.$o] !== undefined)
  ) {
    const v = globalThis.__rt.array_ref(p, n, es > 0 ? es : undefined);
    if (
      p.$w === undefined &&
      v !== null &&
      typeof v === "object" &&
      p.$b[p.$o] === v &&
      globalThis.__rt._boxes !== null
    ) {
      const cur = globalThis.__rt._boxes.get(v);
      const isBoxedSelf = _has_boxed && globalThis.__rt._boxed.has(p.$b) &&
          (Array.isArray(v) || ArrayBuffer.isView(v));
      if (isBoxedSelf && Array.isArray(v) && es > 0) {
        if (_erased_arr_es === null) _erased_arr_es = new WeakMap();
        _erased_arr_es.set(v, es);
      }
      const slotEs = isBoxedSelf ? (es > 0 ? es : totalSize) : totalSize;
      const needEs = slotEs !== undefined && slotEs > 1;
      if (cur === undefined || cur.$b[cur.$o] !== v) {
        globalThis.__rt._boxes.set(v, needEs ? globalThis.__rt.erase(p, slotEs) : p);
      } else if (
        needEs &&
        cur.$b === p.$b &&
        cur.$o === p.$o &&
        cur.$es === undefined &&
        cur.$s === undefined
      ) {
        globalThis.__rt._boxes.set(v, globalThis.__rt.erase(cur, slotEs));
      }
    } else if (
      p.$w !== undefined &&
      v === p.$b &&
      Array.isArray(v) &&
      es > 0 &&
      globalThis.__rt._boxes !== null
    ) {
      if (_erased_arr_es === null) _erased_arr_es = new WeakMap();
      _erased_arr_es.set(v, es);
      const cur = globalThis.__rt._boxes.get(v);
      if (cur === undefined || cur.$b[cur.$o] !== v) {
        const b = globalThis.__rt.box(v);
        globalThis.__rt._boxes.set(v, es > 1 ? globalThis.__rt.erase(b, es) : b);
      } else if (_has_boxed && globalThis.__rt._boxed.has(cur.$b) && es > 1 && cur.$es === undefined) {
        globalThis.__rt._boxes.set(v, globalThis.__rt.erase(cur, es));
      }
    }
    return v;
  }
  return totalSize !== undefined && totalSize > 1 ? globalThis.__rt.erase(p, totalSize) : p;
};

// scale(p, size): the byte view of a pointer to `size`-wide elements, which is
// what `as *const u8` produces -- `{ buf, off * size, sc: size }`, a record that
// is not dereferenceable and exists to be offset in bytes and cast back.
//
// An *address* comes back unchanged, and that is the whole reason this is a
// helper rather than the record literal it used to be: `ptr::null::<i32>()` is
// the number `0`, `is_null` is `self.cast::<u8>().addr() == 0`, and a record
// built out of `(0).buf` names nothing at all.
globalThis.__rt.scale = (p, size, cl, fm) => {
  if (typeof p === "number" || typeof p === "function") return p;
  if (p === null || p === undefined) return 0;
  if (typeof p.$b === "number") return (p.$b + (p.$s !== undefined ? p.$o : p.$o * size)) >>> 0;
  if (_has_dangling && p.$b !== null && typeof p.$b === "object" && p.$b.length === 0 && p.$pr === undefined) {
    const da = globalThis.__rt._dangling_of.get(p.$b);
    if (da !== undefined) return (da + (typeof p.$o === "number" ? (p.$s !== undefined ? p.$o : p.$o * size) : 0)) >>> 0;
  }
  if (globalThis.__rt._flatten_view_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number" && p.$pr === undefined) {
    let fb = p.$b, fo = p.$o, fmul = 1;
    while (fb !== null && typeof fb === "object") {
      const fv = globalThis.__rt._flatten_view_of.get(fb);
      if (fv === undefined) break;
      fmul *= fv.n;
      fb = fv.buf;
    }
    if (fmul > 1) {
      const block = globalThis.__rt._blk_get(fb);
      if (block !== undefined && block.es === size * fmul) {
        if (fo % fmul !== 0) {
          return { $b: fb, $o: fo * size, $s: size * fmul };
        }
        p = { $b: fb, $o: fo / fmul };
        size *= fmul;
      }
    }
  }
  if (globalThis.__rt._element_view_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number" && p.$pr === undefined) {
    const ev = globalThis.__rt._element_view_of.get(p.$b);
    if (ev !== undefined) p = { $b: ev.buf, $o: ev.off + p.$o };
  }
  if (p.$pr !== undefined) {
    let top = p;
    let topPs = p.$ps;
    while (top.$pr !== undefined) {
      if (top.$ps !== undefined) topPs = top.$ps;
      top = top.$pr;
    }
    if (typeof top.$o === "number") {
      if (globalThis.__rt._bv !== null && globalThis.__rt._bv.prefix_ns !== undefined) return globalThis.__rt._bv.prefix_ns(p, size);
      const off = top.$o * (topPs !== undefined ? topPs : size);
      return { $b: top.$b, $o: off, $s: size, $pv: p, $po: off };
    }
    if (topPs !== undefined) {
      throw __rt.abort_error(new Error(
        "mires: a nested zero-offset aggregate field has no byte view",
      ));
    }
  }
  if (globalThis.__rt._unscale_refuse_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const ur = globalThis.__rt._unscale_refuse_of.get(p.$b);
    if (ur !== undefined) {
      const out = ur.origScale !== undefined && !ur.isBv
        ? { $b: ur.buf, $o: ur.off + p.$o * size, $s: ur.origScale }
        : { $b: ur.buf, $o: ur.off + p.$o * size };
      if (ur.pv !== undefined) {
        out.$pv = ur.pv;
        out.$po = ur.po;
      }
      return out;
    }
  }
  if (globalThis.__rt._split_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const sp = globalThis.__rt._split_of.get(p.$b);
    if (sp !== undefined && sp.es === size) {
      if (sp.tail && sp.block.raw === undefined) {
        return { $b: sp.raw, $o: sp.pad + p.$o * sp.es, $s: sp.block.es };
      }
      return { $b: sp.raw, $o: sp.pad + p.$o * sp.es };
    }
  }
  if (globalThis.__rt._region_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const reg = globalThis.__rt._region_of.get(p.$b);
    if (reg !== undefined && reg.es === size) {
      const byteOff = reg.byteBase + p.$o * reg.es;
      if (reg.block.raw !== undefined) {
        return { $b: reg.block.raw, $o: byteOff };
      }
      return { $b: reg.addrBuf, $o: byteOff, $s: reg.block.es };
    }
  }
  if (globalThis.__rt._scalar_view_of !== null) {
    const scalar = globalThis.__rt._scalar_view_of.get(p.$b);
    if (scalar !== undefined) {
      if (scalar.size !== size) {
        throw __rt.abort_error(new Error(
          "mires: a " + scalar.size + "-byte scalar view cannot be scaled as " +
            size + "-byte elements",
        ));
      }
      return { $b: scalar.buf, $o: p.$o * size + scalar.phase };
    }
  }
  const isField = typeof p.$o === "string" || p.$f === 1 || p.$bo !== undefined;
  const targetBuf = isField
    ? globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps)
    : p.$b;
  if (globalThis.__rt._bv !== null && globalThis.__rt._bv.set_cl !== undefined) {
    globalThis.__rt._bv.set_cl(targetBuf, cl === undefined ? false : cl);
  }
  if (fm !== undefined && targetBuf !== null && typeof targetBuf === "object") {
    if (globalThis.__rt._fm_of === null) globalThis.__rt._fm_of = new WeakMap();
    globalThis.__rt._fm_of.set(targetBuf, fm);
  }
  if (isField) {
    return { $b: targetBuf, $o: 0, $s: size };
  }
  return { $b: targetBuf, $o: p.$o * size, $s: size };
};

// Aliasing byte views over wider scalar buffers (`u16/i16/u32/i32/u64/i64/u128/i128/f32/f64/char`).
globalThis.__rt._byte_views = new WeakMap();
globalThis.__rt._prefix_byte_views = new WeakMap();
// Symbol-backed metadata for byte views avoids a mutual WeakMap ephemeron cycle
// between `_byte_views` (`buf -> Map -> view`) and `_byte_view_of` (`view -> { buf }`).
const _bv_info_sym = Symbol("mires.bv_info");
let _bv_info_fb = null;
globalThis.__rt._byte_view_of = {
  get: (k) => {
    if (k === null || typeof k !== "object") return undefined;
    const v = k[_bv_info_sym];
    if (v !== undefined) return v;
    return _bv_info_fb !== null ? _bv_info_fb.get(k) : undefined;
  },
  has: (k) => {
    if (k === null || typeof k !== "object") return false;
    if (k[_bv_info_sym] !== undefined) return true;
    return _bv_info_fb !== null && _bv_info_fb.has(k);
  },
  set(k, v) {
    if (k !== null && typeof k === "object") {
      try {
        Object.defineProperty(k, _bv_info_sym, {
          value: v,
          writable: true,
          configurable: true,
        });
      } catch (_) {
        if (_bv_info_fb === null) _bv_info_fb = new WeakMap();
        _bv_info_fb.set(k, v);
      }
    }
    return this;
  },
};
let _has_byte_views = false;
globalThis.__rt._cl_of = (() => {
  const _sym = Symbol("mires.cl");
  let _fb = null;
  return {
    get: (k) => {
      if (k === null || typeof k !== "object") return undefined;
      const v = k[_sym];
      if (v !== undefined) return v;
      return _fb !== null ? _fb.get(k) : undefined;
    },
    set(k, v) {
      if (k !== null && typeof k === "object") {
        if (k[_sym] === v && (_fb === null || !_fb.has(k))) return this;
        if (v === false && k[_sym] === undefined && _fb === null) {
          const blk = globalThis.__rt._blk_get(k);
          if (blk !== undefined && blk.cl === undefined) return this;
        }
        try {
          k[_sym] = v;
          if (_fb !== null) _fb.delete(k);
          return this;
        } catch (_) {
          if (_fb === null) _fb = new WeakMap();
          _fb.set(k, v);
        }
      }
      return this;
    },
  };
})();
globalThis.__rt._prefix_of = new WeakMap();
let _has_prefix_views = false;

globalThis.__rt._byte_load = (buf, elem, lane, parts, signed) => {
  const v = typeof elem === "string" && !Object.prototype.hasOwnProperty.call(buf, elem) ? undefined : buf[elem];
  if (v === undefined) return undefined;
  let b;
  if (parts.kind === "b") {
    b = v ? 1 : 0;
  } else if (parts.kind === "f") {
    const dv = _fbuf || (_fbuf = new DataView(new ArrayBuffer(8)));
    if (parts.bits === 32) dv.setFloat32(0, v, true);
    else dv.setFloat64(0, v, true);
    b = dv.getUint8(lane);
  } else if (parts.bits <= 32) {
    b = (v >>> (lane * 8)) & 255;
  } else {
    b = Number((BigInt.asUintN(parts.bits, v) >> BigInt(lane * 8)) & BigInt("255"));
  }
  return signed && b > 127 ? b - 256 : b;
};
let _fbuf = null;

globalThis.__rt._byte_store = (buf, elem, lane, parts, byte) => {
  const b = byte & 255;
  const cur = typeof elem === "string" && !Object.prototype.hasOwnProperty.call(buf, elem) ? undefined : buf[elem];
  let out;
  if (parts.kind === "b") {
    out = b !== 0;
  } else if (parts.kind === "f") {
    const dv = _fbuf_w || (_fbuf_w = new DataView(new ArrayBuffer(8)));
    if (parts.bits === 32) {
      dv.setFloat32(0, cur === undefined ? 0 : cur, true);
      dv.setUint8(lane, b);
      out = dv.getFloat32(0, true);
    } else {
      dv.setFloat64(0, cur === undefined ? 0 : cur, true);
      dv.setUint8(lane, b);
      out = dv.getFloat64(0, true);
    }
  } else if (parts.bits <= 32) {
    const shift = lane * 8;
    const raw = (((cur === undefined ? 0 : cur) >>> 0) & ~(255 << shift)) | (b << shift);
    out = parts.bits === 16
      ? (parts.kind === "i" ? (raw << 16) >> 16 : raw & 65535)
      : (parts.kind === "i" ? raw | 0 : raw >>> 0);
  } else {
    const shift = BigInt(lane * 8);
    const curBig = cur === undefined ? BigInt("0") : BigInt.asUintN(parts.bits, cur);
    const next = (curBig & ~(BigInt("255") << shift)) | (BigInt(b) << shift);
    out = parts.kind === "i" ? BigInt.asIntN(parts.bits, next) : BigInt.asUintN(parts.bits, next);
  }
  if (elem === "__proto__") {
    Object.defineProperty(buf, "__proto__", {
      value: out,
      writable: true,
      enumerable: true,
      configurable: true,
    });
  } else {
    buf[elem] = out;
  }
};
let _fbuf_w = null;

globalThis.__rt._byte_view = (buf, size, kind, signed, key, pr, ps, bo) => {
  if (_has_byte_views && buf !== null && typeof buf === "object") {
    const inner = globalThis.__rt._byte_view_of.get(buf);
    if (inner !== undefined) buf = inner.buf;
  }
  const parts = globalThis.__rt._scalar_parts(kind);
  if (parts === null || parts.size !== size || buf === null || typeof buf !== "object") {
    throw __rt.abort_error(new Error(
      "mires: cannot form a byte view of " + kind + " storage",
    ));
  }
  const tag = key === undefined
    ? (signed ? "s:" + kind : kind)
    : ((signed ? "s:" : "u:") + kind + ":k:" + key);
  let views;
  let cacheKey = tag;
  if (pr === undefined) {
    views = globalThis.__rt._byte_views.get(buf);
    if (views === undefined) {
      views = new Map();
      globalThis.__rt._byte_views.set(buf, views);
    }
  } else {
    let pmap = globalThis.__rt._prefix_byte_views.get(buf);
    if (pmap === undefined) {
      pmap = new WeakMap();
      globalThis.__rt._prefix_byte_views.set(buf, pmap);
    }
    let top = pr;
    while (top.$pr !== undefined) top = top.$pr;
    const anchor = typeof top.$b === "object" && top.$b !== null ? top.$b : top;
    views = pmap.get(anchor);
    if (views === undefined) {
      views = new Map();
      pmap.set(anchor, views);
    }
    cacheKey = tag + ":p:" + top.$o + ":" + ps;
  }
  let view = views.get(cacheKey);
  if (view !== undefined) {
    if (bo !== undefined || ps !== undefined) {
      const info = globalThis.__rt._byte_view_of.get(view);
      if (info !== undefined) {
        if (bo !== undefined && info.bo === undefined) info.bo = bo;
        if (ps !== undefined && (info.ps === undefined || ps > info.ps)) info.ps = ps;
      }
    }
    return view;
  }
  const single = key !== undefined;
  if (!single && pr === undefined && globalThis.__rt._is_le && ArrayBuffer.isView(buf)
      && !(buf instanceof DataView) && buf.BYTES_PER_ELEMENT === size) {
    view = _tag_view(new (signed ? Int8Array : Uint8Array)(buf.buffer, buf.byteOffset, buf.byteLength));
    views.set(cacheKey, view);
    globalThis.__rt._byte_view_of.set(view, { buf, size, kind, signed, key });
    _has_byte_views = true;
    return view;
  }
  const load = globalThis.__rt._byte_load;
  const store = globalThis.__rt._byte_store;
  const parseIdx = globalThis.__rt._parse_idx;
  const vs = globalThis.__rt._view_sym;
  _has_views = true;
  const shift = size === 2 ? 1 : size === 4 ? 2 : size === 8 ? 3 : 4;
  const mask = size - 1;
  view = new Proxy([], {
    get(target, prop, receiver) {
      if (prop === vs) return 1;
      if (prop === _bv_info_sym) return target[_bv_info_sym];
      if (typeof prop === "string") {
        if (prop === "length") return single ? size : buf.length * size;
        const idx = parseIdx(prop);
        if (idx >= 0) {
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
          if (single) return load(buf, key, idx, parts, signed);
          return load(buf, idx >>> shift, idx & mask, parts, signed);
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
          const cap = single ? size : buf.length * size;
          if (idx >= cap) {
            throw __rt.abort_error(new Error(
              "mires: byte index " + idx + " is out of bounds of " + cap + "-byte scalar storage",
            ));
          }
          if (single) {
            store(buf, key, idx, parts, value);
            return true;
          }
          store(buf, idx >>> shift, idx & mask, parts, value);
          return true;
        }
      }
      return Reflect.set(target, prop, value, receiver);
    },
    has(target, prop) {
      if (typeof prop === "string") {
        const idx = parseIdx(prop);
        if (idx >= 0) {
          return idx < (single ? size : buf.length * size);
        }
      }
      return Reflect.has(target, prop);
    },
  });
  views.set(cacheKey, view);
  const info = pr === undefined
    ? { buf, size, kind, signed, key }
    : { buf, size, kind, signed, key, pr, ps };
  if (bo !== undefined) info.bo = bo;
  if (ps !== undefined && info.ps === undefined) info.ps = ps;
  globalThis.__rt._byte_view_of.set(view, info);
  _has_byte_views = true;
  return view;
};

// Normalizes byte-granular pointers (scaled non-scalar slots, `_byte_view`,
// pre-retype `raw` heap arrays, and `_uninit_blocks` arrays) for
// `copy`/`copy_nonoverlapping` and extracts the compiler-typed clone policy.
globalThis.__rt._prep_copy = (p, otherSc, otherCl, count) => {
  if (p === null || typeof p !== "object") return { p, cl: undefined, ns: false };
  if (p.$s !== undefined) {
    if (globalThis.__rt._bv_has_scale) {
      if (p.$pv !== undefined || (_has_prefix_views && globalThis.__rt._prefix_of.has(p.$b))) {
        throw __rt.abort_error(new Error(
          "mires: cannot byte-copy through a zero-offset aggregate prefix pointer",
        ));
      }
      const clEntry = globalThis.__rt._cl_of.get(p.$b);
      if (clEntry !== undefined) {
        return { p, cl: clEntry === false ? undefined : clEntry, ns: true };
      }
    } else if (p.$pv !== undefined) {
      throw __rt.abort_error(new Error(
        "mires: cannot byte-copy through a zero-offset aggregate prefix pointer",
      ));
    }
    const blk = globalThis.__rt._blk_get(p.$b);
    if (blk !== undefined) return { p, cl: blk.cl, ns: true };
    return { p, cl: undefined, ns: false };
  }
  const bv = _has_byte_views ? globalThis.__rt._byte_view_of.get(p.$b) : undefined;
  if (bv !== undefined) {
    if (bv.buf.length === 0 || bv.buf[globalThis.__rt._freed] === true) globalThis.__rt._heap_block(bv.buf);
    return { p, cl: undefined, ns: false };
  }
  if (p.$b !== undefined && p.$b !== null) {
    const block = globalThis.__rt._heap_block(p.$b);
    if (block !== undefined) {
      if (block.typed !== undefined && p.$b !== block.typed && block.hdr === undefined) {
        const tail = globalThis.__rt._split_tail_byte(block, p.$o, count, false);
        if (tail !== undefined) {
          return { p: { $b: tail.buf, $o: p.$o - tail.pad }, cl: undefined, ns: false };
        }
        if (globalThis.__rt._region_of !== null && block.regions !== undefined) {
          const rb = globalThis.__rt._region_byte(block, p.$o, count, false);
          if (rb !== undefined) {
            return { p: { $b: rb.buf, $o: p.$o - rb.byteBase }, cl: undefined, ns: false };
          }
          const rf = globalThis.__rt._region_find_at(block, p.$o);
          if (rf !== undefined) {
            if (rf.sk !== undefined) {
              if (globalThis.__rt._bv_has_sk) {
                return {
                  p: { $b: globalThis.__rt._byte_view(rf.buf, rf.es, rf.sk, false), $o: p.$o - rf.byteBase },
                  cl: undefined,
                  ns: false,
                };
              }
            }
            return { p: { $b: rf.buf, $o: p.$o - rf.byteBase, $s: rf.es }, cl: rf.cl, ns: true };
          }
        }
        if (block.sk !== undefined) {
          if (globalThis.__rt._bv_has_sk) {
            return {
              p: { $b: globalThis.__rt._byte_view(block.typed, block.es, block.sk, false), $o: p.$o },
              cl: undefined,
              ns: false,
            };
          }
        }
        return { p: { $b: block.typed, $o: p.$o, $s: block.es }, cl: block.cl, ns: true };
      }
      if (
        block.fresh &&
        otherSc !== undefined &&
        (!block.zeroed || (p.$o === 0 && count === block.bytes && block.bytes % otherSc === 0)) &&
        p.$o % otherSc === 0 &&
        count % otherSc === 0
      ) {
        const typed = new Array(Math.floor(block.bytes / otherSc));
        if (Array.isArray(p.$b)) p.$b.length = 0;
        else { p.$b[globalThis.__rt._retyped] = true; _has_retyped = true; }
        block.raw = p.$b;
        block.typed = typed;
        _has_typed_blocks = true;
        block.es = otherSc;
        block.fresh = false;
        block.zeroed = false;
        if (otherCl !== undefined) block.cl = otherCl;
        typed[_blk] = block;
        if (_has_minted_addrs) {
          const base = globalThis.__rt._addrs.get(p.$b);
          if (base !== undefined) {
            globalThis.__rt._addrs.set(typed, base);
            const k = globalThis.__rt._addrHeap.get(p.$b);
            if (k !== undefined) {
              globalThis.__rt._addrHeap.set(typed, k);
              globalThis.__rt._addrHeap.delete(p.$b);
            }
          }
        }
        return { p: { $b: typed, $o: p.$o, $s: otherSc }, cl: otherCl, ns: true };
      }
    } else if (otherSc !== undefined && globalThis.__rt._uninit_blocks !== null) {
      const ub = globalThis.__rt._uninit_blocks.get(p.$b);
      if (ub !== undefined && ub.typed !== undefined && p.$b !== ub.typed && ub.es === otherSc && ub.sk === undefined) {
        return { p: { $b: ub.typed, $o: p.$o, $s: ub.es }, cl: ub.cl, ns: true };
      }
    }
  }
  return { p, cl: undefined, ns: false };
};

// Slow-path raw byte read/write over retyped `raw` arrays (both separate-array
// and in-place `_bv === null` retypes), scaled non-scalar pointers, and freed
// heap blocks (no eager Proxy required).
globalThis.__rt._bv_read = (buf, off, sc, signed) => {
  if (sc !== undefined) {
    throw __rt.abort_error(new Error(
      "mires: cannot view " + sc + "-byte non-scalar elements as a byte slice",
    ));
  }
  if (globalThis.__rt._blocks !== null && buf !== null && buf !== undefined) {
    const block = globalThis.__rt._heap_block(buf);
    if (block !== undefined && block.hdr === undefined) {
      const storage = block.typed !== undefined
        ? (buf !== block.typed ? block.typed : undefined)
        : (block.es > 1 ? buf : undefined);
      if (storage !== undefined) {
        if (block.es === 1 && (storage instanceof Uint8Array || storage instanceof Int8Array || (Array.isArray(storage) && Array.isArray(buf) && block.cl === undefined))) {
          const b = storage[off];
          if (b === undefined) return undefined;
          return signed ? (b << 24) >> 24 : (b & 255);
        }
        if (block.typed !== undefined && buf !== block.typed) {
          const tail = globalThis.__rt._split_tail_byte(block, off, 1, false);
          if (tail !== undefined) {
            const b = tail.buf[off - tail.pad];
            if (b === undefined) return undefined;
            return signed ? (b << 24) >> 24 : (b & 255);
          }
          if (globalThis.__rt._region_of !== null) {
            const rb = globalThis.__rt._region_byte(block, off, 1, false);
            if (rb !== undefined) {
              const b = rb.buf[off - rb.byteBase];
              if (b === undefined) return undefined;
              return signed ? (b << 24) >> 24 : (b & 255);
            }
          }
        }
        if (block.sk === undefined) {
          if (block.pbv !== undefined && block.split === undefined) {
            const cap = storage.length * block.es;
            if (off < 0 || off >= cap) {
              throw __rt.abort_error(new Error(
                "mires: byte index " + off + " is out of bounds of " + cap + "-byte scalar storage",
              ));
            }
            return block.pbv(signed)[off];
          }
          throw __rt.abort_error(new Error(
            "mires: cannot view " + block.es + "-byte non-scalar elements as a byte slice",
          ));
        }
        const cap = storage.length * block.es;
        if (off < 0 || off >= cap) {
          throw __rt.abort_error(new Error(
            "mires: byte index " + off + " is out of bounds of " + cap + "-byte scalar storage",
          ));
        }
        const parts = globalThis.__rt._scalar_parts(block.sk);
        const elem = Math.floor(off / block.es);
        return globalThis.__rt._byte_load(storage, elem, off - elem * block.es, parts, signed);
      }
    }
  }
  return buf[off];
};

globalThis.__rt._bv_write = (buf, off, sc, value) => {
  if (sc !== undefined) {
    throw __rt.abort_error(new Error(
      "mires: cannot view " + sc + "-byte non-scalar elements as a byte slice",
    ));
  }
  if (globalThis.__rt._blocks !== null && buf !== null && buf !== undefined) {
    const block = globalThis.__rt._heap_block(buf);
    if (block !== undefined && block.hdr === undefined) {
      const storage = block.typed !== undefined
        ? (buf !== block.typed ? block.typed : undefined)
        : (block.es > 1 ? buf : undefined);
      if (storage !== undefined) {
        if (block.es === 1 && (storage instanceof Uint8Array || storage instanceof Int8Array || (Array.isArray(storage) && Array.isArray(buf) && block.cl === undefined))) {
          storage[off] = value;
          return;
        }
        if (block.typed !== undefined && buf !== block.typed) {
          if (block.sk === undefined && block.pbv !== undefined && block.split === undefined) {
            const cap = storage.length * block.es;
            if (off < 0 || off >= cap) {
              throw __rt.abort_error(new Error(
                "mires: byte index " + off + " is out of bounds of " + cap + "-byte scalar storage",
              ));
            }
            block.pbv(false)[off] = value;
            return;
          }
          const tail = globalThis.__rt._split_tail_byte(block, off, 1, true);
          if (tail !== undefined) {
            tail.buf[off - tail.pad] = value;
            return;
          }
          if (globalThis.__rt._rg !== null) {
            const rb = globalThis.__rt._region_byte(block, off, 1, true);
            if (rb !== undefined) {
              rb.buf[off - rb.byteBase] = value;
              return;
            }
          }
        }
        if (block.sk === undefined) {
          if (block.pbv !== undefined && block.split === undefined) {
            const cap = storage.length * block.es;
            if (off < 0 || off >= cap) {
              throw __rt.abort_error(new Error(
                "mires: byte index " + off + " is out of bounds of " + cap + "-byte scalar storage",
              ));
            }
            block.pbv(false)[off] = value;
            return;
          }
          throw __rt.abort_error(new Error(
            "mires: cannot view " + block.es + "-byte non-scalar elements as a byte slice",
          ));
        }
        const cap = storage.length * block.es;
        if (off < 0 || off >= cap) {
          throw __rt.abort_error(new Error(
            "mires: byte index " + off + " is out of bounds of " + cap + "-byte scalar storage",
          ));
        }
        const parts = globalThis.__rt._scalar_parts(block.sk);
        const elem = Math.floor(off / block.es);
        globalThis.__rt._byte_store(storage, elem, off - elem * block.es, parts, value);
        return;
      }
    }
    if (block !== undefined && block.es === 1 && block.fresh) block.fresh = false;
  }
  globalThis.__rt._set_prop(buf, off, value);
};

// Compile-time boolean knobs folded by `mires-runtime` when their respective
// callers are unreachable, letting `_bv_enable` omit dead sub-hooks with zero
// residual declarations in minified output.
globalThis.__rt._bv_has_sk = true;
globalThis.__rt._bv_has_scale = true;
globalThis.__rt._bv_has_fb = true;
globalThis.__rt._bv_has_slice = true;
globalThis.__rt._bv_has_bsr = true;
globalThis.__rt._bv_has_copy = true;
globalThis.__rt._bv_has_wb = true;
globalThis.__rt._bv_has_bytes = true;
globalThis.__rt._bv_has_raw_buf = true;
globalThis.__rt._bv_has_us = true;
globalThis.__rt._bv_has_thin = true;
globalThis.__rt._bv_has_sign = true;

// Installs the lazy wide-byte-view dispatch table into `__rt._bv`. Included in
// extracted shims only when a program reaches wide byte views.
globalThis.__rt._bv_enable = (() => {
  const hooks = {
    is_bv(buf) {
      return _has_byte_views && globalThis.__rt._byte_view_of.has(buf);
    },
    get_bv(buf) {
      return _has_byte_views ? globalThis.__rt._byte_view_of.get(buf) : undefined;
    },
    unwrap_buf(buf) {
      if (globalThis.__rt._sign_view_of !== null) {
        const sv = globalThis.__rt._sign_view_of.get(buf);
        if (sv !== undefined) buf = sv;
      }
      if (_has_byte_views) {
        const bv = globalThis.__rt._byte_view_of.get(buf);
        if (bv !== undefined) {
          if (bv.pr !== undefined) {
            let top = bv.pr;
            while (top.$pr !== undefined) top = top.$pr;
            return top.$b;
          }
          return bv.buf;
        }
      }
      if (globalThis.__rt._bv_has_scale) {
        const pref = _has_prefix_views ? globalThis.__rt._prefix_of.get(buf) : undefined;
        if (pref !== undefined) return pref.buf;
      }
      return buf;
    },
  };
  if (globalThis.__rt._bv_has_scale) {
    hooks.get_pref = (buf) => (_has_prefix_views ? globalThis.__rt._prefix_of.get(buf) : undefined);
    hooks.set_cl = (buf, cl) => {
      if (buf !== null && typeof buf === "object") globalThis.__rt._cl_of.set(buf, cl);
    };
    hooks.prefix_ns = (p, size) => {
      let top = p;
      let topPs = p.$ps;
      while (top.$pr !== undefined) {
        if (top.$ps !== undefined) topPs = top.$ps;
        top = top.$pr;
      }
      const ps = topPs !== undefined ? topPs : size;
      const off = top.$o * ps;
      const marker = _tag_view([]);
      globalThis.__rt._prefix_of.set(marker, { buf: top.$b, ps });
      _has_prefix_views = true;
      return { $b: marker, $o: off, $s: size, $pv: p, $po: off };
    };
  }
  if (globalThis.__rt._bv_has_fb) {
    hooks.field_back = (p) => {
      if (_has_byte_views) {
        const bv = globalThis.__rt._byte_view_of.get(p.$b);
        if (bv !== undefined) {
          const s = bv.size;
          if (bv.key !== undefined && bv.pr === undefined) {
            return _mk_fp(bv.buf, bv.key, p.$o, s, bv.bo, bv.ps, !!bv.f);
          }
          const buf = bv.buf;
          if (buf !== null && typeof buf === "object" && globalThis.__rt._field_view_of !== null) {
            const fv = globalThis.__rt._field_view_of.get(buf);
            if (fv !== undefined) {
              return _mk_fp(fv.obj, fv.key, p.$o, s, fv.bo, fv.ps, fv.f);
            }
          }
          if (buf !== null && typeof buf === "object" && globalThis.__rt._boxes !== null) {
            const slot = globalThis.__rt._boxes.get(buf);
            if (slot !== undefined && slot.$f === 1) {
              return _mk_fp(slot.$b, slot.$o, p.$o, s, slot.$bo, slot.$ps, true);
            }
            if (_has_boxed && globalThis.__rt._boxed.has(buf)) {
              const held = buf[0];
              if (held !== null && typeof held === "object") {
                const hslot = globalThis.__rt._boxes.get(held);
                if (hslot !== undefined && hslot.$f === 1) {
                  return _mk_fp(hslot.$b, hslot.$o, p.$o, s, hslot.$bo, hslot.$ps, true);
                }
              }
            }
          }
        }
      }
      return undefined;
    };
  }
  if (globalThis.__rt._bv_has_slice) {
    hooks.slice = (p, len, byte) => {
      const signed = byte < 0;
      const bv = _has_byte_views ? globalThis.__rt._byte_view_of.get(p.$b) : undefined;
      if (bv !== undefined) {
        if (len > 0) {
          const cap = bv.key !== undefined ? bv.size : bv.buf.length * bv.size;
          if (p.$o < 0 || p.$o + len > cap) {
            throw __rt.abort_error(new Error(
              "mires: byte slice of " + len + " bytes at offset " + p.$o +
                " exceeds " + cap + "-byte scalar storage",
            ));
          }
        }
        let buf = p.$b;
        if (bv.signed !== signed) {
          if (globalThis.__rt._bv_has_sk) {
            buf = globalThis.__rt._pod_byte_views !== null && bv.dag !== undefined
              ? globalThis.__rt._pod_byte_view(bv.buf, bv.size, bv.dag, signed, bv.key)
              : globalThis.__rt._byte_view(bv.buf, bv.size, bv.kind, signed, bv.key, bv.pr, bv.ps, bv.bo);
          }
        }
        return { $b: buf, $o: p.$o, $l: len };
      }
      if (p.$es !== undefined && p.$es > 1) {
        if (globalThis.__rt._element_view_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number" && p.$pr === undefined) {
          const ev = globalThis.__rt._element_view_of.get(p.$b);
          if (ev !== undefined) {
            p = p.$sk !== undefined
              ? { $b: ev.buf, $o: ev.off + p.$o, $es: p.$es, $sk: p.$sk }
              : { $b: ev.buf, $o: ev.off + p.$o, $es: p.$es };
          }
        }
        if (p.$sk === undefined) {
          if (len > 0) {
            throw __rt.abort_error(new Error(
              "mires: cannot view " + p.$es + "-byte non-scalar elements as a byte slice",
            ));
          }
          return { $b: p.$b, $o: typeof p.$o === "number" ? p.$o * p.$es : 0, $l: 0 };
        }
        if (globalThis.__rt._bv_has_sk) {
          const single = typeof p.$o !== "number" || p.$pr !== undefined || p.$bo !== undefined;
          const boff = single ? 0 : p.$o * p.$es;
          if (len > 0) {
            const cap = single ? p.$es : p.$b.length * p.$es;
            if (boff < 0 || boff + len > cap) {
              throw __rt.abort_error(new Error(
                "mires: byte slice of " + len + " bytes at offset " + boff +
                  " exceeds " + cap + "-byte scalar storage",
              ));
            }
          }
          const view = globalThis.__rt._byte_view(
            p.$b, p.$es, p.$sk, signed, single ? p.$o : undefined, p.$pr, p.$ps !== undefined ? p.$ps : p.$es, p.$bo,
          );
          return { $b: view, $o: boff, $l: len };
        }
      }
      return { $b: p.$b, $o: p.$o, $l: len };
    };
    if (globalThis.__rt._bv_has_sign) {
      hooks.sign_slice = (s) => globalThis.__rt.byte_sign(s, true);
    }
  }
  if (globalThis.__rt._bv_has_bsr) {
    hooks.byte_slice_ref = (p, signed) => {
      const bv = _has_byte_views ? globalThis.__rt._byte_view_of.get(p.$b) : undefined;
      if (bv !== undefined) {
        if (p.$l > 0) {
          const cap = bv.key !== undefined ? bv.size : bv.buf.length * bv.size;
          if (p.$o < 0 || p.$o + p.$l > cap) {
            throw __rt.abort_error(new Error(
              "mires: byte slice of " + p.$l + " bytes at offset " + p.$o +
                " exceeds " + cap + "-byte scalar storage",
            ));
          }
        }
        if (bv.signed !== signed) {
          if (globalThis.__rt._bv_has_sk) {
            return {
              $b: globalThis.__rt._pod_byte_views !== null && bv.dag !== undefined
                ? globalThis.__rt._pod_byte_view(bv.buf, bv.size, bv.dag, signed, bv.key)
                : globalThis.__rt._byte_view(bv.buf, bv.size, bv.kind, signed, bv.key, bv.pr, bv.ps, bv.bo),
              $o: p.$o,
              $l: p.$l,
            };
          }
        }
        return p;
      }
      if (p.$s !== undefined) {
        if (p.$l > 0) {
          throw __rt.abort_error(new Error(
            "mires: cannot view " + p.$s + "-byte non-scalar elements as a byte slice",
          ));
        }
        return p;
      }
      if (p.$l === 0 && p.$b != null && typeof p.$b === "object" && p.$b[globalThis.__rt._freed] === true) {
        return p;
      }
      const block = globalThis.__rt._heap_block(p.$b);
      if (block !== undefined) {
        if (block.typed !== undefined && p.$b !== block.typed && block.hdr === undefined) {
          if (block.es === 1 && (block.typed instanceof Uint8Array || block.typed instanceof Int8Array || (Array.isArray(block.typed) && Array.isArray(p.$b) && block.cl === undefined))) {
            const slice = { $b: block.typed, $o: p.$o, $l: p.$l };
            if (globalThis.__rt._bv_has_sign && signed) return globalThis.__rt.byte_sign(slice, true);
            return slice;
          }
          if (block.sk === undefined && block.pbv !== undefined && block.split === undefined) {
            if (p.$l > 0) {
              const cap = block.typed.length * block.es;
              if (p.$o < 0 || p.$o + p.$l > cap) {
                throw __rt.abort_error(new Error(
                  "mires: byte slice of " + p.$l + " bytes at offset " + p.$o +
                    " exceeds " + cap + "-byte scalar storage",
                ));
              }
            }
            return { $b: block.pbv(signed), $o: p.$o, $l: p.$l };
          }
          const tail = globalThis.__rt._split_tail_byte(block, p.$o, p.$l, p.$l > 0);
          if (tail !== undefined) {
            const slice = { $b: tail.buf, $o: p.$o - tail.pad, $l: p.$l };
            if (globalThis.__rt._bv_has_sign && signed) return globalThis.__rt.byte_sign(slice, true);
            return slice;
          }
          if (globalThis.__rt._rg !== null) {
            const rb = globalThis.__rt._region_byte(block, p.$o, p.$l, p.$l > 0);
            if (rb !== undefined) {
              const slice = { $b: rb.buf, $o: p.$o - rb.byteBase, $l: p.$l };
              if (globalThis.__rt._bv_has_sign && signed) return globalThis.__rt.byte_sign(slice, true);
              return slice;
            }
          }
          if (block.sk === undefined) {
            if (p.$l > 0) {
              throw __rt.abort_error(new Error(
                "mires: cannot view " + block.es + "-byte non-scalar elements as a byte slice",
              ));
            }
            return p;
          }
          if (globalThis.__rt._bv_has_sk) {
            if (p.$l > 0) {
              const cap = block.typed.length * block.es;
              if (p.$o < 0 || p.$o + p.$l > cap) {
                throw __rt.abort_error(new Error(
                  "mires: byte slice of " + p.$l + " bytes at offset " + p.$o +
                    " exceeds " + cap + "-byte scalar storage",
                ));
              }
            }
            return {
              $b: globalThis.__rt._byte_view(block.typed, block.es, block.sk, signed),
              $o: p.$o,
              $l: p.$l,
            };
          }
        }
        if (block.es === 1) block.fresh = false;
      }
      return p;
    };
  }
  if (globalThis.__rt._bv_has_copy) {
    hooks.prep_copy_pair = (dst, src, count) => {
      const origDst = dst, origSrc = src;
      let sp = globalThis.__rt._prep_copy(src, undefined, undefined, count);
      let dp = globalThis.__rt._prep_copy(dst, sp.ns ? sp.p.$s : undefined, sp.cl, count);
      if (!sp.ns && dp.ns) sp = globalThis.__rt._prep_copy(src, dp.p.$s, dp.cl, count);
      if (dp.p.$s !== sp.p.$s) {
        if (dp.p.$s !== undefined && sp.p.$s === undefined && origDst !== null && typeof origDst === "object") {
          const dBlk = globalThis.__rt._blk_get(origDst.$b);
          if (dBlk !== undefined && dBlk.typed !== undefined && dBlk.pbv !== undefined && dBlk.split === undefined && typeof origDst.$o === "number") {
            dp = { p: { $b: dBlk.pbv(false), $o: origDst.$o }, cl: undefined, ns: false };
          } else if (origDst.$s === undefined && dBlk !== undefined && dBlk.typed !== undefined && origDst.$b !== dBlk.typed) {
            const tail = globalThis.__rt._split_tail_byte(dBlk, origDst.$o, count, true);
            if (tail !== undefined) {
              dp = { p: { $b: tail.buf, $o: origDst.$o - tail.pad }, cl: undefined, ns: false };
            }
          }
        } else if (sp.p.$s !== undefined && dp.p.$s === undefined && origSrc !== null && typeof origSrc === "object") {
          const sBlk = globalThis.__rt._blk_get(origSrc.$b);
          if (sBlk !== undefined && sBlk.typed !== undefined && sBlk.pbv !== undefined && sBlk.split === undefined && typeof origSrc.$o === "number") {
            sp = { p: { $b: sBlk.pbv(false), $o: origSrc.$o }, cl: undefined, ns: false };
          } else if (origSrc.$s === undefined && sBlk !== undefined && sBlk.typed !== undefined && origSrc.$b !== sBlk.typed) {
            const tail = globalThis.__rt._split_tail_byte(sBlk, origSrc.$o, count, true);
            if (tail !== undefined) {
              sp = { p: { $b: tail.buf, $o: origSrc.$o - tail.pad }, cl: undefined, ns: false };
            }
          }
        }
      }
      return {
        dst: dp.p,
        src: sp.p,
        fromNs: sp.ns || dp.ns,
        cl: sp.cl !== undefined ? sp.cl : dp.cl,
      };
    };
  }
  if (globalThis.__rt._bv_has_wb) {
    hooks.write_bytes = (dst, byte, count) => {
      const bv = _has_byte_views ? globalThis.__rt._byte_view_of.get(dst.$b) : undefined;
      if (bv === undefined && dst.$b !== undefined && dst.$b !== null) {
        const block = globalThis.__rt._heap_block(dst.$b);
        if (block !== undefined && block.typed !== undefined && dst.$b !== block.typed && block.hdr === undefined) {
          if (block.es === 1 && (block.typed instanceof Uint8Array || block.typed instanceof Int8Array || (Array.isArray(block.typed) && Array.isArray(dst.$b) && block.cl === undefined))) {
            return { $b: block.typed, $o: dst.$o };
          }
          if (block.sk === undefined && block.pbv !== undefined && block.split === undefined) {
            return { $b: block.pbv(false), $o: dst.$o };
          }
          const tail = globalThis.__rt._split_tail_byte(block, dst.$o, count, true);
          if (tail !== undefined) return { $b: tail.buf, $o: dst.$o - tail.pad };
          if (globalThis.__rt._rg !== null) {
            const rb = globalThis.__rt._region_byte(block, dst.$o, count, true);
            if (rb !== undefined) return { $b: rb.buf, $o: dst.$o - rb.byteBase };
          }
          if (block.sk === undefined) {
            throw __rt.abort_error(new Error(
              "mires: `write_bytes` of the byte " + byte + " over the byte view of " +
                block.es + "-byte non-scalar elements",
            ));
          }
          if (globalThis.__rt._bv_has_sk) {
            return {
              $b: globalThis.__rt._byte_view(block.typed, block.es, block.sk, false),
              $o: dst.$o,
            };
          }
        }
      }
      return dst;
    };
  }
  if (globalThis.__rt._bv_has_bytes) {
    hooks.bytes = (p) => {
      if (_has_byte_views && globalThis.__rt._byte_view_of.has(p.$b)) return p;
      const block = globalThis.__rt._heap_block(p.$b);
      if (block === undefined || block.typed === undefined || p.$b === block.typed || block.hdr !== undefined) {
        return p;
      }
      if (block.es === 1 && (block.typed instanceof Uint8Array || block.typed instanceof Int8Array || (Array.isArray(block.typed) && Array.isArray(p.$b) && block.cl === undefined))) {
        return { $b: block.typed, $o: p.$o };
      }
      const tail = globalThis.__rt._split_tail_byte(block, p.$o, 0, false);
      if (tail !== undefined) return { $b: tail.buf, $o: p.$o - tail.pad };
      if (block.sk === undefined && block.pbv !== undefined && block.split === undefined) {
        return { $b: block.pbv(false), $o: p.$o };
      }
      if (block.sk !== undefined) {
        if (globalThis.__rt._bv_has_sk) {
          return {
            $b: globalThis.__rt._byte_view(block.typed, block.es, block.sk, false),
            $o: p.$o,
          };
        }
      }
      return { $b: block.typed, $o: p.$o, $s: block.es };
    };
  }
  if (globalThis.__rt._bv_has_raw_buf) {
    hooks.raw_buf = (buf) => {
      if (buf !== null && typeof buf === "object" && (buf.length === 0 || buf[globalThis.__rt._retyped] === true)) {
        const blk = globalThis.__rt._heap_block(buf);
        if (blk !== undefined && blk.typed !== undefined && buf !== blk.typed && blk.hdr === undefined) {
          if (blk.es === 1 && (blk.typed instanceof Uint8Array || blk.typed instanceof Int8Array || (Array.isArray(blk.typed) && Array.isArray(buf) && blk.cl === undefined))) {
            return blk.typed;
          }
          if (blk.sk === undefined) {
            throw __rt.abort_error(new Error(
              "mires: cannot view " + blk.es + "-byte non-scalar elements as a byte array",
            ));
          }
          if (globalThis.__rt._bv_has_sk) {
            return globalThis.__rt._byte_view(blk.typed, blk.es, blk.sk, false);
          }
        }
      }
      return buf;
    };
  }
  if (globalThis.__rt._bv_has_us) {
    hooks.region_scalar = (r, byteOff, size, kind, sv) => {
      if (r.es === 1) return sv({ $b: r.buf, $o: byteOff - r.byteBase }, size, kind);
      if (ArrayBuffer.isView(r.buf) && !(r.buf instanceof DataView)) {
        const u8 = new Uint8Array(r.buf.buffer, r.buf.byteOffset, r.buf.byteLength);
        return sv({ $b: u8, $o: byteOff - r.byteBase }, size, kind);
      }
      if (globalThis.__rt._bv_has_sk) {
        return sv(
          { $b: globalThis.__rt._byte_view(r.buf, r.es, r.sk, false), $o: byteOff - r.byteBase },
          size,
          kind,
        );
      }
      return undefined;
    };
    hooks.unscale_scalar = (p, size, mk, kind, sv) => {
      const bv = _has_byte_views ? globalThis.__rt._byte_view_of.get(p.$b) : undefined;
      if (bv !== undefined) {
        if (bv.buf.length === 0 || bv.buf[globalThis.__rt._freed] === true) globalThis.__rt._heap_block(bv.buf);
        if (bv.kind === kind) {
          if (p.$pv !== undefined) {
            if (p.$o !== p.$po) {
              if (typeof p.$o === "number") {
                return {
                  $b: globalThis.__rt._unscale_refuse_view(
                    p.$b,
                    p.$o,
                    size,
                    bv.size,
                    true,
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
          if (bv.key !== undefined && p.$o === 0) {
            if (bv.pr !== undefined) return { $b: bv.buf, $o: bv.key, $pr: bv.pr, $ps: bv.ps };
            const out = { $b: bv.buf, $o: bv.key };
            if (bv.bo !== undefined) out.$bo = bv.bo;
            if (bv.ps !== undefined) out.$ps = bv.ps;
            return out;
          }
          if (bv.key === undefined && p.$o % size === 0) return { $b: bv.buf, $o: p.$o / size };
        }
        return sv(p, size, kind);
      }
      const block = globalThis.__rt._heap_block(p.$b);
      if (block !== undefined && block.typed !== undefined && p.$b !== block.typed && block.hdr === undefined) {
        if (globalThis.__rt._region_of !== null && block.regions !== undefined && typeof p.$o === "number") {
          const regSlot = globalThis.__rt._region_get_or_create(block, p.$b, p.$o, size, kind, undefined, undefined, undefined, sv);
          if (regSlot !== undefined) return regSlot;
        }
        if (block.sk === undefined) {
          if (block.pbv !== undefined && block.split === undefined && typeof p.$o === "number") {
            return sv({ $b: block.pbv(false), $o: p.$o }, size, kind);
          }
          if (typeof p.$o === "number" && p.$o >= block.es && block.regions === undefined) {
            if (block.split !== undefined && block.split.tail === true) {
              const sp = block.split;
              if (sp.es === 1 && p.$o >= sp.pad && p.$o <= sp.end) {
                return sv({ $b: sp.buf, $o: p.$o - sp.pad }, size, kind);
              }
              if (sp.es === size && p.$o >= sp.pad && p.$o <= sp.end && (p.$o - sp.pad) % size === 0) {
                return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
              }
            } else if (block.split === undefined) {
              const sp = globalThis.__rt._split_init(block.typed, block, p.$o, size, undefined, 0);
              if (sp !== undefined) return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
            }
          }
          if (globalThis.__rt._rg !== null && typeof p.$o === "number") {
            const regSlot = globalThis.__rt._region_get_or_create(block, p.$b, p.$o, size, kind, undefined, undefined, undefined, sv);
            if (regSlot !== undefined) return regSlot;
          }
          if (block.es !== size) {
            throw __rt.abort_error(new Error(
              "mires: this heap block already holds " + block.es +
                "-byte elements, so it cannot be read as " + size + "-byte ones",
            ));
          }
          throw __rt.abort_error(new Error(
            "mires: cannot view " + block.es + "-byte non-scalar elements as " + kind,
          ));
        }
        if (block.es !== size) {
          if (ArrayBuffer.isView(block.typed)) {
            if (globalThis.__rt._bv_has_sk) {
              return sv(
                { $b: globalThis.__rt._byte_view(block.typed, block.es, block.sk, false), $o: p.$o },
                size,
                kind,
              );
            }
          }
          if (globalThis.__rt._rg !== null && typeof p.$o === "number") {
            const regSlot = globalThis.__rt._region_get_or_create(block, p.$b, p.$o, size, kind, undefined, undefined, undefined, sv);
            if (regSlot !== undefined) return regSlot;
          }
          throw __rt.abort_error(new Error(
            "mires: this heap block already holds " + block.es +
              "-byte elements, so it cannot be read as " + size + "-byte ones",
          ));
        }
        if (block.sk !== kind || p.$o % size !== 0) {
          if (globalThis.__rt._bv_has_sk) {
            return sv(
              { $b: globalThis.__rt._byte_view(block.typed, block.es, block.sk, false), $o: p.$o },
              size,
              kind,
            );
          }
        }
        return { $b: block.typed, $o: p.$o / size };
      }
      return undefined;
    };
  }
  if (globalThis.__rt._bv_has_thin) {
    hooks.thin = (p, size, signed, refuseView) => {
      const bv = _has_byte_views ? globalThis.__rt._byte_view_of.get(p.$b) : undefined;
      if (bv !== undefined) {
        if (size === 1) {
          if (bv.signed !== signed) {
            if (globalThis.__rt._bv_has_sk) {
              const view = globalThis.__rt._pod_byte_views !== null && bv.dag !== undefined
                ? globalThis.__rt._pod_byte_view(bv.buf, bv.size, bv.dag, signed, bv.key)
                : globalThis.__rt._byte_view(bv.buf, bv.size, bv.kind, signed, bv.key, bv.pr, bv.ps, bv.bo);
              return p.$pv !== undefined ? { $b: view, $o: p.$o, $pv: p.$pv, $po: p.$po } : { $b: view, $o: p.$o };
            }
          }
          return p;
        }
        if (bv.buf.length === 0 || bv.buf[globalThis.__rt._freed] === true) globalThis.__rt._heap_block(bv.buf);
        if (bv.size !== size) {
          if (globalThis.__rt._pod_elem_view_of !== null && bv.key === undefined && p.$pv === undefined) {
            const pev = globalThis.__rt._pod_elem_view_of.get(bv.buf);
            if (pev !== undefined && pev.count > 0 && bv.size * pev.count === size) {
              if (pev.key !== undefined) {
                if (p.$o === 0) {
                  return { $b: pev.buf, $o: pev.key, $f: 1, $bo: pev.bo, $ps: pev.ps };
                }
              } else if (p.$o % size === 0) {
                return { $b: pev.buf, $o: p.$o / size };
              }
            }
          }
          if (globalThis.__rt._flatten_view_of !== null && bv.key === undefined && p.$pv === undefined) {
            let fb = bv.buf, fmul = 1;
            while (fb !== null && typeof fb === "object") {
              const fv = globalThis.__rt._flatten_view_of.get(fb);
              if (fv === undefined) break;
              fmul *= fv.n;
              fb = fv.buf;
            }
            if (fmul > 1 && bv.size * fmul === size) {
              if (p.$o % size !== 0) {
                throw __rt.abort_error(new Error(
                  "mires: byte offset " + p.$o + " is not a multiple of " +
                    size + ", so it does not name an element",
                ));
              }
              return { $b: fb, $o: p.$o / size };
            }
          }
          if (refuseView !== undefined && typeof p.$o === "number") {
            return { $b: refuseView(p.$b, p.$o, size, bv.size, true), $o: 0 };
          }
          throw __rt.abort_error(new Error(
            "mires: this pointer is a byte view of " + bv.size +
              "-byte elements, not of " + size + "-byte ones",
          ));
        }
        if (p.$pv !== undefined) {
          if (p.$o !== p.$po) {
            if (refuseView !== undefined && typeof p.$o === "number") {
              return {
                $b: refuseView(
                  p.$b,
                  p.$o,
                  size,
                  bv.size,
                  true,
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
        if (bv.key !== undefined) {
          if (p.$o < 0 && bv.pr === undefined) {
            return _mk_fp(bv.buf, bv.key, p.$o, undefined, bv.bo, bv.ps, false);
          }
          if (p.$o !== 0) {
            if (refuseView !== undefined && typeof p.$o === "number") {
              return {
                $b: refuseView(
                  p.$b,
                  p.$o,
                  size,
                  bv.size,
                  true,
                  "mires: byte offset " + p.$o + " leaves its scalar field",
                ),
                $o: 0,
              };
            }
            throw __rt.abort_error(new Error(
              "mires: byte offset " + p.$o + " leaves its scalar field",
            ));
          }
          if (bv.pr !== undefined) return { $b: bv.buf, $o: bv.key, $pr: bv.pr, $ps: bv.ps };
          const out = { $b: bv.buf, $o: bv.key };
          if (bv.bo !== undefined) out.$bo = bv.bo;
          if (bv.ps !== undefined) out.$ps = bv.ps;
          return out;
        }
        if (p.$o % size !== 0) {
          if (refuseView !== undefined && typeof p.$o === "number") {
            return {
              $b: refuseView(
                p.$b,
                p.$o,
                size,
                bv.size,
                true,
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
        return { $b: bv.buf, $o: p.$o / size };
      }
      if (size === 1 && p.$es !== undefined && p.$es > 1) {
        if (globalThis.__rt._element_view_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number" && p.$pr === undefined) {
          const ev = globalThis.__rt._element_view_of.get(p.$b);
          if (ev !== undefined) {
            p = p.$sk !== undefined
              ? { $b: ev.buf, $o: ev.off + p.$o, $es: p.$es, $sk: p.$sk }
              : { $b: ev.buf, $o: ev.off + p.$o, $es: p.$es };
          }
        }
        if (globalThis.__rt._scalar_view_of !== null) {
          const scalar = globalThis.__rt._scalar_view_of.get(p.$b);
          if (scalar !== undefined) {
            const off = p.$o * scalar.size + scalar.phase;
            const ibv = _has_byte_views ? globalThis.__rt._byte_view_of.get(scalar.buf) : undefined;
            if (ibv !== undefined && ibv.signed !== signed) {
              if (globalThis.__rt._bv_has_sk) {
                return { $b: globalThis.__rt._byte_view(ibv.buf, ibv.size, ibv.kind, signed, ibv.key, ibv.pr, ibv.ps, ibv.bo), $o: off };
              }
            }
            return { $b: scalar.buf, $o: off };
          }
        }
        if (p.$sk !== undefined) {
          if (globalThis.__rt._bv_has_sk) {
            const single = typeof p.$o !== "number" || p.$pr !== undefined || p.$bo !== undefined;
            const view = globalThis.__rt._byte_view(
              p.$b, p.$es, p.$sk, signed, single ? p.$o : undefined, p.$pr, p.$ps !== undefined ? p.$ps : p.$es, p.$bo,
            );
            if (p.$pr !== undefined) return { $b: view, $o: 0, $pv: p, $po: 0 };
            return { $b: view, $o: single ? 0 : p.$o * p.$es };
          }
        }
        if (typeof p.$o === "string" || p.$f === 1 || p.$bo !== undefined) {
          return { $b: globalThis.__rt._field_view(p.$b, p.$o, p.$bo, p.$f === 1, p.$ps), $o: 0, $s: p.$es };
        }
        return { $b: p.$b, $o: typeof p.$o === "number" ? p.$o * p.$es : 0, $s: p.$es };
      }
      if ("$b" in p && p.$b !== undefined && p.$b !== null) {
        const block = globalThis.__rt._blk_get(p.$b);
        if (block !== undefined && block.typed !== undefined && p.$b !== block.typed && block.hdr === undefined) {
          if (size === 1) {
            if (block.es === 1 && (block.typed instanceof Uint8Array || block.typed instanceof Int8Array || (Array.isArray(block.typed) && Array.isArray(p.$b) && block.cl === undefined))) {
              const slot = { $b: block.typed, $o: p.$o };
              if (globalThis.__rt._bv_has_sign && signed) return globalThis.__rt.byte_sign(slot, true);
              return slot;
            }
            const tail = globalThis.__rt._split_tail_byte(block, p.$o, 0, false);
            if (tail !== undefined) {
              if (globalThis.__rt._bv_has_sign && signed) return globalThis.__rt.byte_sign({ $b: tail.buf, $o: p.$o - tail.pad }, true);
              return p;
            }
            if (block.sk === undefined && block.pbv !== undefined && block.split === undefined) {
              return { $b: block.pbv(signed), $o: p.$o };
            }
            if (block.sk !== undefined) {
              if (globalThis.__rt._bv_has_sk) {
                return { $b: globalThis.__rt._byte_view(block.typed, block.es, block.sk, signed), $o: p.$o };
              }
            }
            return { $b: block.typed, $o: p.$o, $s: block.es };
          }
          if (p.$es === undefined) {
            if (globalThis.__rt._rg !== null && typeof p.$o === "number" && (block.regions !== undefined || (block.es !== size && block.split === undefined))) {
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
              if (refuseView !== undefined && typeof p.$o === "number") {
                return {
                  $b: refuseView(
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
              throw __rt.abort_error(new Error(
                "mires: byte offset " + p.$o + " is not a multiple of " +
                  size + ", so it does not name an element",
              ));
            }
            return { $b: block.typed, $o: p.$o / size };
          }
        }
      }
      return undefined;
    };
  }
  globalThis.__rt._bv = hooks;
  return hooks;
})();

globalThis.__rt.read_byte = (p, signed) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && typeof p === "number" && (p | 0) < 0) {
    return globalThis.__rt._w2.load_byte(p, !!signed);
  }
  if (p.$s === undefined) {
    const b = p.$b;
    if (b instanceof Uint8Array && !_has_retyped && !_has_freed_ta) {
      const v = b[p.$o];
      if (v !== undefined) return signed ? ((v << 24) >> 24) : v;
    } else if (
      !(_has_retyped && b[globalThis.__rt._retyped] === true) &&
      !(_has_freed_ta && b[globalThis.__rt._freed] === true)
    ) {
      const blk = globalThis.__rt._blocks !== null ? b[globalThis.__rt._blk] : undefined;
      if (blk === undefined || blk.es === 1) {
        const v = b[p.$o];
        if (v !== undefined) return signed ? ((v << 24) >> 24) : v;
      }
    }
  }
  return _read_byte_slow(p, signed);
};
function _read_byte_slow(p, signed) {
  if (p.$s !== undefined && globalThis.__rt._fm_of !== null) {
    const hit = globalThis.__rt._resolve_fm(p, 1);
    if (hit !== undefined) {
      const v = hit.$b[hit.$o];
      return signed ? ((v << 24) >> 24) : (v & 0xff);
    }
  }
  return globalThis.__rt._bv_read(p.$b, p.$o, p.$s, !!signed);
}

globalThis.__rt.write_byte = (p, value) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && typeof p === "number" && (p | 0) < 0) {
    globalThis.__rt._w2.store_byte(p, value);
    return;
  }
  if (
    p.$s === undefined && p.$b.length !== 0 &&
    !(_has_retyped && p.$b[globalThis.__rt._retyped] === true) &&
    !(_has_freed_ta && p.$b[globalThis.__rt._freed] === true)
  ) {
    const blk = globalThis.__rt._blk_get(p.$b);
    if (blk === undefined || blk.es === 1) {
      if (blk !== undefined && blk.fresh) blk.fresh = false;
      globalThis.__rt._set_prop(p.$b, p.$o, value);
      return;
    }
  }
  _write_byte_slow(p, value);
};
function _write_byte_slow(p, value) {
  if (p.$s !== undefined && globalThis.__rt._fm_of !== null) {
    const hit = globalThis.__rt._resolve_fm(p, 1);
    if (hit !== undefined) {
      globalThis.__rt._set_prop(hit.$b, hit.$o, value);
      return;
    }
  }
  globalThis.__rt._bv_write(p.$b, p.$o, p.$s, value);
}

globalThis.__rt.read_byte_at = (buf, off, signed) => {
  if (buf instanceof Uint8Array && !_has_retyped && !_has_freed_ta) {
    const v = buf[off];
    if (v !== undefined) return signed ? ((v << 24) >> 24) : v;
  } else if (
    !(_has_retyped && buf[globalThis.__rt._retyped] === true) &&
    !(_has_freed_ta && buf[globalThis.__rt._freed] === true)
  ) {
    const blk = globalThis.__rt._blocks !== null ? buf[globalThis.__rt._blk] : undefined;
    if (blk === undefined || blk.es === 1) {
      const v = buf[off];
      if (v !== undefined) return signed ? ((v << 24) >> 24) : v;
    }
  }
  return globalThis.__rt._bv_read(buf, off, undefined, !!signed);
};

globalThis.__rt.write_byte_at = (buf, off, value) => {
  if (
    buf.length !== 0 &&
    !(_has_retyped && buf[globalThis.__rt._retyped] === true) &&
    !(_has_freed_ta && buf[globalThis.__rt._freed] === true)
  ) {
    const blk = globalThis.__rt._blk_get(buf);
    if (blk === undefined || blk.es === 1) {
      if (blk !== undefined && blk.fresh) blk.fresh = false;
      globalThis.__rt._set_prop(buf, off, value);
      return;
    }
  }
  globalThis.__rt._bv_write(buf, off, undefined, value);
};

globalThis.__rt.scale_scalar = (p, size, kind, signed) => {
  globalThis.__rt._bv_enable;
  if (typeof p === "number" || typeof p === "function") return p;
  if (p === null || p === undefined) return 0;
  if (p.$b === null) {
    const off = typeof p.$o === "number" ? p.$o : 0;
    const byteOff = (p.$s !== undefined ? off : off * size) >>> 0;
    if (byteOff === 0) {
      return p.$l !== undefined ? { $b: null, $o: 0, $l: p.$l } : 0;
    }
    if (byteOff < 4096) {
      const d = globalThis.__rt._dangling(byteOff);
      return p.$l !== undefined ? { $b: d.$b, $o: 0, $l: p.$l } : d;
    }
    return p.$l !== undefined ? { $b: byteOff, $o: 0, $l: p.$l } : byteOff;
  }
  if (p.$b === undefined) return p;
  if (typeof p.$b === "number") return (p.$b + (p.$s !== undefined ? p.$o : p.$o * size)) >>> 0;
  if (_has_dangling && p.$b !== null && typeof p.$b === "object" && p.$b.length === 0 && p.$pr === undefined) {
    const da = globalThis.__rt._dangling_of.get(p.$b);
    if (da !== undefined) return (da + (typeof p.$o === "number" ? (p.$s !== undefined ? p.$o : p.$o * size) : 0)) >>> 0;
  }
  if (globalThis.__rt._unscale_refuse_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const ur = globalThis.__rt._unscale_refuse_of.get(p.$b);
    if (ur !== undefined) {
      if (ur.isBv) {
        const slot = ur.pv !== undefined
          ? { $b: ur.buf, $o: ur.off + p.$o * size, $pv: ur.pv, $po: ur.po }
          : { $b: ur.buf, $o: ur.off + p.$o * size };
        if (globalThis.__rt._bv_has_sign && signed) return globalThis.__rt.byte_sign(slot, true);
        return slot;
      }
      if (ur.origScale !== undefined && ur.origScale === size) {
        return { $b: globalThis.__rt._byte_view(ur.buf, size, kind, !!signed), $o: ur.off + p.$o * size };
      }
      return { $b: ur.buf, $o: ur.off + p.$o * size, $s: ur.origScale };
    }
  }
  if (globalThis.__rt._region_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number") {
    const reg = globalThis.__rt._region_of.get(p.$b);
    if (reg !== undefined && reg.es === size && reg.sk === undefined) {
      const byteOff = reg.byteBase + p.$o * reg.es;
      if (reg.block.raw !== undefined) return { $b: reg.block.raw, $o: byteOff };
    }
  }
  if (globalThis.__rt._element_view_of !== null && p.$b !== null && typeof p.$b === "object" && typeof p.$o === "number" && p.$pr === undefined) {
    const ev = globalThis.__rt._element_view_of.get(p.$b);
    if (ev !== undefined) p = { $b: ev.buf, $o: ev.off + p.$o };
  }
  if (p.$pr !== undefined) {
    const view = globalThis.__rt._byte_view(
      p.$b, size, kind, !!signed, p.$o, p.$pr, p.$ps !== undefined ? p.$ps : size,
    );
    return { $b: view, $o: 0, $pv: p, $po: 0 };
  }
  if (globalThis.__rt._scalar_view_of !== null) {
    const scalar = globalThis.__rt._scalar_view_of.get(p.$b);
    if (scalar !== undefined) {
      if (scalar.size !== size) {
        throw __rt.abort_error(new Error(
          "mires: a " + scalar.size + "-byte scalar view cannot be scaled as " +
            size + "-byte elements",
        ));
      }
      return { $b: scalar.buf, $o: p.$o * size + scalar.phase };
    }
  }
  if (p.$s !== undefined) {
    return p;
  }
  if (typeof p.$o !== "number" || p.$f === 1 || p.$bo !== undefined) {
    return { $b: globalThis.__rt._byte_view(p.$b, size, kind, !!signed, p.$o, undefined, p.$ps, p.$bo), $o: 0 };
  }
  return { $b: globalThis.__rt._byte_view(p.$b, size, kind, !!signed), $o: p.$o * size };
};

globalThis.__rt._sign_views = null;
globalThis.__rt._sign_view_of = null;

// Switches signedness (`u8` <-> `i8`) on a wider-scalar byte view (`_byte_view`,
// `Uint8Array`/`Int8Array` buffers, or retyped allocation raw pointers), leaving
// ordinary plain-JS byte arrays unchanged.
globalThis.__rt.byte_sign = (p, signed) => {
  globalThis.__rt._bv_enable;
  if (p !== null && typeof p === "object") {
    const wrap = (view) =>
      p.$l !== undefined ? { $b: view, $o: p.$o, $l: p.$l } : { $b: view, $o: p.$o };
    if (_has_byte_views) {
      const bv = globalThis.__rt._byte_view_of.get(p.$b);
      if (bv !== undefined && bv.signed !== signed) {
        if (globalThis.__rt._bv_has_sk) {
          const view = globalThis.__rt._pod_byte_views !== null && bv.dag !== undefined
            ? globalThis.__rt._pod_byte_view(bv.buf, bv.size, bv.dag, signed, bv.key)
            : globalThis.__rt._byte_view(bv.buf, bv.size, bv.kind, signed, bv.key, bv.pr, bv.ps, bv.bo);
          if (p.$l !== undefined) return { $b: view, $o: p.$o, $l: p.$l };
          return p.$pv !== undefined ? { $b: view, $o: p.$o, $pv: p.$pv, $po: p.$po } : { $b: view, $o: p.$o };
        }
      }
    }
    const block = p.$b !== undefined && p.$b !== null ? globalThis.__rt._blk_get(p.$b) : undefined;
    if (block !== undefined && block.typed !== undefined && p.$b !== block.typed && block.hdr === undefined && block.sk !== undefined) {
      if (globalThis.__rt._bv_has_sk) {
        return wrap(globalThis.__rt._byte_view(block.typed, block.es, block.sk, signed));
      }
    }
    if ((signed && p.$b instanceof Uint8Array) || (!signed && p.$b instanceof Int8Array)) {
      if (block !== undefined && block.es === 1 && block.hdr === undefined) {
        if (signed && block.typed instanceof Int8Array) {
          return wrap(block.typed);
        }
        if (!signed && block.raw instanceof Uint8Array && block.raw.buffer === p.$b.buffer) {
          return wrap(block.raw);
        }
        if (block.fresh && block.typed === undefined) {
          const next = new (signed ? Int8Array : Uint8Array)(p.$b.buffer, p.$b.byteOffset, p.$b.byteLength);
          block.raw = p.$b;
          block.typed = next;
          _has_typed_blocks = true;
          block.fresh = false;
          next[_blk] = block;
          if (_has_minted_addrs) {
            const base = globalThis.__rt._addrs.get(p.$b);
            if (base !== undefined) {
              globalThis.__rt._addrs.set(next, base);
              const k = globalThis.__rt._addrHeap.get(p.$b);
              if (k !== undefined) { globalThis.__rt._addrHeap.set(next, k); globalThis.__rt._addrHeap.delete(p.$b); }
            }
          }
          return wrap(next);
        }
      }
      if (globalThis.__rt._sign_view_of !== null) {
        const orig = globalThis.__rt._sign_view_of.get(p.$b);
        if (orig !== undefined && ((signed && orig instanceof Int8Array) || (!signed && orig instanceof Uint8Array))) {
          return wrap(orig);
        }
      }
      if (globalThis.__rt._sign_views === null) globalThis.__rt._sign_views = new WeakMap();
      if (globalThis.__rt._sign_view_of === null) globalThis.__rt._sign_view_of = new WeakMap();
      let view = globalThis.__rt._sign_views.get(p.$b);
      if (view === undefined) {
        view = _tag_view(new (signed ? Int8Array : Uint8Array)(p.$b.buffer, p.$b.byteOffset, p.$b.byteLength));
        globalThis.__rt._sign_views.set(p.$b, view);
        globalThis.__rt._sign_view_of.set(view, p.$b);
      }
      return wrap(view);
    }
    if (
      p.$s === undefined &&
      p.$b !== null &&
      typeof p.$b === "object" &&
      !(p.$b instanceof Uint8Array) &&
      !(p.$b instanceof Int8Array)
    ) {
      const wantSigned = !!signed;
      if (typeof p.$o === "string" || p.$f === 1) {
        const keyStr = String(p.$o);
        const wrapField = (view) => {
          const out = { $b: view, $o: p.$o };
          if (p.$l !== undefined) out.$l = p.$l;
          if (p.$bo !== undefined) out.$bo = p.$bo;
          if (p.$f !== undefined) out.$f = p.$f;
          if (p.$ps !== undefined) out.$ps = p.$ps;
          if (p.$pr !== undefined) out.$pr = p.$pr;
          return out;
        };
        if (globalThis.__rt._sign_view_of !== null) {
          const orig = globalThis.__rt._sign_view_of.get(p.$b);
          if (orig !== undefined) {
            const cached = globalThis.__rt._sign_views.get(orig);
            if (cached !== undefined && cached.f !== undefined) {
              const fEntry = cached.f.get(keyStr);
              if (fEntry !== undefined && ((wantSigned && fEntry.u === p.$b) || (!wantSigned && fEntry.s === p.$b))) {
                return wrapField(orig);
              }
            }
          }
        }
        if (globalThis.__rt._sign_views === null) globalThis.__rt._sign_views = new WeakMap();
        if (globalThis.__rt._sign_view_of === null) globalThis.__rt._sign_view_of = new WeakMap();
        let entry = globalThis.__rt._sign_views.get(p.$b);
        if (entry === undefined) {
          entry = { s: undefined, u: undefined, f: undefined };
          globalThis.__rt._sign_views.set(p.$b, entry);
        }
        if (entry.f === undefined) entry.f = new Map();
        let fEntry = entry.f.get(keyStr);
        if (fEntry === undefined) {
          fEntry = { s: undefined, u: undefined };
          entry.f.set(keyStr, fEntry);
        }
        const slotKey = wantSigned ? "s" : "u";
        let view = fEntry[slotKey];
        if (view === undefined) {
          const target = p.$b;
          const vs = globalThis.__rt._view_sym;
          _has_views = true;
          view = new Proxy(target, {
            get(t, prop, receiver) {
              if (prop === vs) return 1;
              if (prop === keyStr) {
                const v = Object.prototype.hasOwnProperty.call(t, prop) ? t[prop] : undefined;
                return typeof v === "number" ? (wantSigned ? (v << 24) >> 24 : (v & 255)) : v;
              }
              return Reflect.get(t, prop, t);
            },
            set(t, prop, value, receiver) {
              if (prop === keyStr && typeof value === "number") {
                value = wantSigned ? (value & 255) : ((value << 24) >> 24);
                globalThis.__rt._set_prop(t, prop, value);
                return true;
              }
              return Reflect.set(t, prop, value, t);
            },
            defineProperty(t, prop, desc) {
              if (
                prop === keyStr &&
                desc !== null &&
                typeof desc === "object" &&
                Object.prototype.hasOwnProperty.call(desc, "value") &&
                typeof desc.value === "number"
              ) {
                const next = Object.assign(Object.create(null), desc);
                next.value = wantSigned ? (desc.value & 255) : ((desc.value << 24) >> 24);
                return Reflect.defineProperty(t, prop, next);
              }
              return Reflect.defineProperty(t, prop, desc);
            },
          });
          fEntry[slotKey] = view;
          globalThis.__rt._sign_view_of.set(view, target);
        }
        return wrapField(view);
      }
      if (globalThis.__rt._sign_view_of !== null) {
        const orig = globalThis.__rt._sign_view_of.get(p.$b);
        if (orig !== undefined) {
          const cached = globalThis.__rt._sign_views.get(orig);
          if (cached !== undefined && ((wantSigned && cached.u === p.$b) || (!wantSigned && cached.s === p.$b))) {
            return wrap(orig);
          }
        }
      }
      if (globalThis.__rt._sign_views === null) globalThis.__rt._sign_views = new WeakMap();
      if (globalThis.__rt._sign_view_of === null) globalThis.__rt._sign_view_of = new WeakMap();
      let entry = globalThis.__rt._sign_views.get(p.$b);
      if (entry === undefined) {
        entry = { s: undefined, u: undefined, f: undefined };
        globalThis.__rt._sign_views.set(p.$b, entry);
      }
      const slotKey = wantSigned ? "s" : "u";
      let view = entry[slotKey];
      if (view === undefined) {
        const target = p.$b;
        const vs = globalThis.__rt._view_sym;
        _has_views = true;
        view = new Proxy(target, {
          get(t, prop, receiver) {
            if (prop === vs) return 1;
            const v = Reflect.get(t, prop, t);
            if (typeof prop === "string" && typeof v === "number" && (prop === "0" || /^[1-9]\d*$/.test(prop))) {
              return wantSigned ? (v << 24) >> 24 : (v & 255);
            }
            return v;
          },
          set(t, prop, value, receiver) {
            if (typeof prop === "string" && typeof value === "number" && (prop === "0" || /^[1-9]\d*$/.test(prop))) {
              value = wantSigned ? (value & 255) : ((value << 24) >> 24);
            }
            return Reflect.set(t, prop, value, t);
          },
        });
        entry[slotKey] = view;
        globalThis.__rt._sign_view_of.set(view, target);
      }
      return wrap(view);
    }
  }
  return p;
};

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

// ---------------------------------------------------------------------------
// Native String and Vec primitives
// ---------------------------------------------------------------------------
//
// Whole-program representation analysis may prove that an ordinary Rust
// `String` or `Vec<T>` can stay in a native host representation for its whole
// lifetime. These helpers implement only the operations JavaScript cannot
// spell inline without duplicating exact UTF-8 or slot-clearing logic. Rust
// still computes capacity growth and runs element drops before shrinking.

globalThis.__rt._num_dv = new DataView(new ArrayBuffer(8));

globalThis.__rt._f64_decomp = (mag) => {
  const dv = globalThis.__rt._num_dv;
  dv.setFloat64(0, mag, false);
  const hi = dv.getUint32(0, false);
  const lo = dv.getUint32(4, false);
  const expBits = (hi >>> 20) & 0x7ff;
  const frac = (BigInt(hi & 0xfffff) << BigInt("32")) | BigInt(lo);
  if (expBits === 0) return [frac, -1074];
  return [(BigInt("1") << BigInt("52")) | frac, expBits - 1075];
};

globalThis.__rt._f64_shortest_dk = (magnitude) => {
  const rendered = String(magnitude).toLowerCase();
  const exponentAt = rendered.indexOf("e");
  const mantissa = exponentAt < 0 ? rendered : rendered.slice(0, exponentAt);
  const exponent = exponentAt < 0 ? 0 : Number(rendered.slice(exponentAt + 1));
  const point = mantissa.indexOf(".");
  const fractionDigits = point < 0 ? 0 : mantissa.length - point - 1;
  let digits = point < 0 ? mantissa : mantissa.slice(0, point) + mantissa.slice(point + 1);
  let power = exponent - fractionDigits;
  while (digits.length > 1 && digits.endsWith("0")) {
    digits = digits.slice(0, -1);
    power += 1;
  }
  let significand = BigInt(digits);
  if ((significand & BigInt("1")) === BigInt("0") && magnitude !== 0) {
    const parts = globalThis.__rt._f64_decomp(magnitude);
    const mantissaBits = parts[0];
    const binaryPower = parts[1];
    let binaryNumerator;
    let binaryDenominator;
    if (binaryPower >= 0) {
      binaryNumerator = mantissaBits << BigInt(binaryPower);
      binaryDenominator = BigInt("1");
    } else {
      binaryNumerator = mantissaBits;
      binaryDenominator = BigInt("1") << BigInt(-binaryPower);
    }
    const decimalScale = BigInt("10") ** BigInt(Math.abs(power));
    const decimalNumerator = power >= 0 ? significand * decimalScale : significand;
    const decimalDenominator = power >= 0 ? BigInt("1") : decimalScale;
    const midpointNumerator = power >= 0
      ? (BigInt("2") * significand + BigInt("1")) * decimalScale
      : BigInt("2") * significand + BigInt("1");
    const midpointDenominator = power >= 0 ? BigInt("2") : BigInt("2") * decimalScale;
    const exactMidpoint =
      binaryNumerator * midpointDenominator ===
      midpointNumerator * binaryDenominator;
    const belowValue =
      decimalNumerator * binaryDenominator <
      binaryNumerator * decimalDenominator;
    if (exactMidpoint && belowValue) significand += BigInt("1");
  }
  digits = significand.toString();
  return [digits, digits.length + power];
};

globalThis.__rt._f32_shortest_dk = (mag) => {
  const dv = globalThis.__rt._num_dv;
  dv.setFloat32(0, mag, false);
  const bits = dv.getUint32(0, false);
  const expBits = (bits >>> 23) & 0xff;
  const frac = bits & 0x7fffff;
  const ONE = BigInt("1");
  const TWO = BigInt("2");
  const TEN = BigInt("10");
  let m;
  let e;
  let lowerHalf;
  if (expBits === 0) {
    m = BigInt(frac);
    e = -149;
    lowerHalf = false;
  } else {
    m = BigInt(0x800000 | frac);
    e = expBits - 150;
    lowerHalf = frac === 0 && expBits > 1;
  }
  const acceptBounds = (m & ONE) === BigInt("0");
  let r = m << ONE;
  let s = TWO;
  let mPlus = ONE;
  let mMinus = ONE;
  if (lowerHalf) {
    r <<= ONE;
    s <<= ONE;
    mPlus <<= ONE;
  }
  if (e >= 0) {
    const eb = BigInt(e);
    r <<= eb;
    mPlus <<= eb;
    mMinus <<= eb;
  } else {
    s <<= BigInt(-e);
  }
  let k = Math.ceil(Math.log10(mag));
  if (k > 0) s *= TEN ** BigInt(k);
  else if (k < 0) {
    const p = TEN ** BigInt(-k);
    r *= p;
    mPlus *= p;
    mMinus *= p;
  }
  while (acceptBounds ? (r + mPlus >= s) : (r + mPlus > s)) {
    s *= TEN;
    k += 1;
  }
  while (acceptBounds ? ((r + mPlus) * TEN < s) : ((r + mPlus) * TEN <= s)) {
    r *= TEN;
    mPlus *= TEN;
    mMinus *= TEN;
    k -= 1;
  }
  let digits = "";
  for (;;) {
    r *= TEN;
    mPlus *= TEN;
    mMinus *= TEN;
    const d = r / s;
    r = r % s;
    const low = acceptBounds ? (r <= mMinus) : (r < mMinus);
    const high = acceptBounds ? (r + mPlus >= s) : (r + mPlus > s);
    if (!low && !high) digits += d.toString();
    else if (low && !high) {
      digits += d.toString();
      break;
    } else if (high && !low) {
      digits += (d + ONE).toString();
      break;
    } else {
      digits += (r * TWO < s ? d : d + ONE).toString();
      break;
    }
  }
  return [digits, k];
};

// Rust's default f64 Display uses the shortest round-tripping decimal in fixed
// notation. JavaScript supplies the same shortest digits, but uses exponent
// notation at its own thresholds (`< 1e-6` or `>= 1e21`) and resolves an exact
// decimal midpoint toward an even significand. Rust's Dragon fallback resolves
// that midpoint upward.
//
// In `[1e-6, 1e21)`, ECMA-262 `Number::toString` always formats in fixed
// notation without trailing fractional zeros. An exact midpoint requires
// `0.5 * 10^p <= half_ulp(mag) = 2^(e-1)`, so `significand + 0.5 >= 2^52`
// (>= 16 significant digits) AND an even last significant digit. Any shorter
// fixed string (`<= 15` chars) or string ending in an odd ASCII digit (`1,3,5,7,9`)
// cannot be an ambiguous midpoint and matches Rust Display identically.
globalThis.__rt.f64_display_str = (value) => {
  if (Number.isNaN(value)) return "NaN";
  if (value === Infinity) return "inf";
  if (value === -Infinity) return "-inf";
  if (Object.is(value, -0)) return "-0";
  if (value === 0) return "0";
  if (Number.isSafeInteger(value)) return String(value);
  const negative = value < 0;
  const mag = negative ? -value : value;
  if (mag >= 1e-6 && mag < 1e21) {
    const s = String(value);
    if (s.length <= 15 || (s.charCodeAt(s.length - 1) & 1) === 1) return s;
  }
  const dk = globalThis.__rt._f64_shortest_dk(mag);
  const digits = dk[0];
  const decimalAt = dk[1];
  let text;
  if (decimalAt <= 0) text = "0." + "0".repeat(-decimalAt) + digits;
  else if (decimalAt >= digits.length) text = digits + "0".repeat(decimalAt - digits.length);
  else text = digits.slice(0, decimalAt) + "." + digits.slice(decimalAt);
  return negative ? "-" + text : text;
};

globalThis.__rt.native_f64_to_string = (value) => {
  const text = globalThis.__rt.f64_display_str(value);
  // Every character of the rendering is ASCII: its UTF-16 length is its UTF-8
  // length, and an owned `String` built from it is exact-fit.
  return { text: text, cap: text.length, len: text.length };
};

// Rust's default f32 Display: exact shortest round-tripping binary32 decimal in
// fixed notation (matching core::num::imp::flt2dec).
globalThis.__rt.f32_display_str = (value) => {
  if (Number.isNaN(value)) return "NaN";
  if (value === Infinity) return "inf";
  if (value === -Infinity) return "-inf";
  if (Object.is(value, -0)) return "-0";
  if (value === 0) return "0";
  if (Number.isInteger(value) && value >= -16777216 && value <= 16777216) return String(value);
  const negative = value < 0;
  const dk = globalThis.__rt._f32_shortest_dk(negative ? -value : value);
  const digits = dk[0];
  const decimalAt = dk[1];
  let text;
  if (decimalAt <= 0) text = "0." + "0".repeat(-decimalAt) + digits;
  else if (decimalAt >= digits.length) text = digits + "0".repeat(decimalAt - digits.length);
  else text = digits.slice(0, decimalAt) + "." + digits.slice(decimalAt);
  return negative ? "-" + text : text;
};

globalThis.__rt.native_f32_to_string = (value) => {
  const text = globalThis.__rt.f32_display_str(value);
  return { text: text, cap: text.length, len: text.length };
};

// Exact IEEE-754 round-half-to-even fixed-precision float formatter for both f64
// and f32 (every finite f32 has the exact same rational value in binary64).
globalThis.__rt.fmt_float_fixed = (val, prec, signPlus) => {
  if (Number.isNaN(val)) return "NaN";
  if (val === Infinity) return signPlus ? "+inf" : "inf";
  if (val === -Infinity) return "-inf";
  const neg = val < 0 || Object.is(val, -0);
  const sign = neg ? "-" : (signPlus ? "+" : "");
  const mag = neg ? -val : val;
  if (mag === 0) return prec === 0 ? sign + "0" : sign + "0." + "0".repeat(prec);
  if (prec >= 0 && prec <= 6) {
    const scaled = mag * _FMT_POW10[prec];
    if (scaled < 1e12 && Math.abs(scaled - Math.floor(scaled) - 0.5) > 1e-3) {
      return sign + mag.toFixed(prec);
    }
  }
  const parts = globalThis.__rt._f64_decomp(mag);
  const mant = parts[0];
  const exp2 = parts[1];
  if (exp2 >= 0) {
    const intStr = (mant << BigInt(exp2)).toString();
    return prec === 0 ? sign + intStr : sign + intStr + "." + "0".repeat(prec);
  }
  const shift = -exp2;
  const FIVE = BigInt("5");
  const ONE = BigInt("1");
  const ZERO = BigInt("0");
  if (prec >= shift) {
    const exact = (mant * (FIVE ** BigInt(shift))).toString();
    const trail = "0".repeat(prec - shift);
    if (exact.length <= shift) {
      return sign + "0." + "0".repeat(shift - exact.length) + exact + trail;
    }
    const split = exact.length - shift;
    return sign + exact.slice(0, split) + "." + exact.slice(split) + trail;
  }
  const k = shift - prec;
  const num = mant * (FIVE ** BigInt(prec));
  const kb = BigInt(k);
  let q = num >> kb;
  const rem = num & ((ONE << kb) - ONE);
  const half = ONE << BigInt(k - 1);
  if (rem > half || (rem === half && (q & ONE) !== ZERO)) q += ONE;
  const s = q.toString();
  if (prec === 0) return sign + s;
  if (s.length <= prec) return sign + "0." + "0".repeat(prec - s.length) + s;
  const split = s.length - prec;
  return sign + s.slice(0, split) + "." + s.slice(split);
};
const _FMT_POW10 = [1, 10, 100, 1000, 10000, 100000, 1000000];

// Integer hex formatting matching Rust `{:x}`/`{:X}`/`{:0Wx}`/`{:#0Wx}` for all
// signed and unsigned integer widths (8..=128 bits). Note Rust `{:#X}` uses
// lowercase `0x` prefix with uppercase hex digits.
globalThis.__rt.fmt_int_hex = (val, bits, upper, width, zeroPad, alt) => {
  let u;
  if (bits <= 32) {
    u = bits === 32 ? (val >>> 0) : (val & ((1 << bits) - 1));
  } else {
    u = BigInt.asUintN(bits, val);
  }
  let digits = u.toString(16);
  if (upper) digits = digits.toUpperCase();
  const prefix = alt ? "0x" : "";
  if (width > 0) {
    if (zeroPad) {
      const pad = width - prefix.length;
      return prefix + (pad > digits.length ? digits.padStart(pad, "0") : digits);
    }
    const full = prefix + digits;
    return full.length < width ? full.padStart(width, " ") : full;
  }
  return prefix + digits;
};

// Integer decimal formatting matching Rust `{:0W}`/`{:+0W}`/`{:W}`/`{:+}` for all
// signed and unsigned integer widths (8..=128 bits).
globalThis.__rt.fmt_int_dec = (val, width, zeroPad, signPlus) => {
  const neg = val < 0;
  const sign = neg ? "-" : (signPlus ? "+" : "");
  const digits = neg ? String(-val) : String(val);
  if (width > 0) {
    if (zeroPad) {
      const pad = width - sign.length;
      return sign + (pad > digits.length ? digits.padStart(pad, "0") : digits);
    }
    const full = sign + digits;
    return full.length < width ? full.padStart(width, " ") : full;
  }
  return sign + digits;
};

// Shared core for host-delegated core::fmt::float parts builders (`mires_fmt_f64_parts`,
// `mires_fmt_f32_parts`, and `mires_fmt_float_parts`) feeding Formatter::pad_formatted_parts.
// Modes: 0=fixed(prec), 1=shortest(minPrec), 2=exp_exact_lo(prec), 3=exp_exact_hi(prec),
// 4=exp_short_lo, 5=exp_short_hi. Writes ASCII bytes into outPtr (len >= 800) and part
// descriptors into metaPtr (len >= 10). Never throws.
globalThis.__rt._fmt_float_core = (val, mode, param, forceSign, outPtr, metaPtr, shortestFn) => {
  const obuf = outPtr.$b;
  const ooff = outPtr.$o;
  const mbuf = metaPtr.$b;
  const moff = metaPtr.$o;
  let pos = 0;
  let np = 0;
  const pushCopy = (str) => {
    const start = pos;
    for (let i = 0; i < str.length; i++) obuf[ooff + pos++] = str.charCodeAt(i);
    mbuf[moff + 2 + np * 2] = 0;
    mbuf[moff + 3 + np * 2] = (start << 16) | str.length;
    np += 1;
  };
  const pushZero = (count) => {
    if (count <= 0) return;
    mbuf[moff + 2 + np * 2] = 1;
    mbuf[moff + 3 + np * 2] = count;
    np += 1;
  };
  if (Number.isNaN(val)) {
    mbuf[moff] = 0;
    pushCopy("NaN");
    mbuf[moff + 1] = np;
    return;
  }
  if (val === Infinity) {
    mbuf[moff] = forceSign ? 2 : 0;
    pushCopy("inf");
    mbuf[moff + 1] = np;
    return;
  }
  if (val === -Infinity) {
    mbuf[moff] = 1;
    pushCopy("inf");
    mbuf[moff + 1] = np;
    return;
  }
  const neg = val < 0 || Object.is(val, -0);
  mbuf[moff] = neg ? 1 : (forceSign ? 2 : 0);
  const mag = neg ? -val : val;
  const ONE = BigInt("1");
  const TWO = BigInt("2");
  const FIVE = BigInt("5");
  const TEN = BigInt("10");
  const ZERO = BigInt("0");
  if (mode === 0) {
    const prec = param;
    if (mag === 0) {
      if (prec === 0) pushCopy("0");
      else {
        pushCopy("0.");
        pushZero(prec);
      }
    } else {
      const decomp = globalThis.__rt._f64_decomp(mag);
      const mant = decomp[0];
      const exp2 = decomp[1];
      if (exp2 >= 0) {
        const intStr = (mant << BigInt(exp2)).toString();
        if (prec === 0) pushCopy(intStr);
        else {
          pushCopy(intStr + ".");
          pushZero(prec);
        }
      } else {
        const shift = -exp2;
        if (prec >= shift) {
          const exact = (mant * (FIVE ** BigInt(shift))).toString();
          if (exact.length <= shift) {
            pushCopy("0.");
            pushZero(shift - exact.length);
            pushCopy(exact);
            pushZero(prec - shift);
          } else {
            const split = exact.length - shift;
            pushCopy(exact.slice(0, split) + "." + exact.slice(split));
            pushZero(prec - shift);
          }
        } else {
          const k = shift - prec;
          const num = mant * (FIVE ** BigInt(prec));
          const kb = BigInt(k);
          let q = num >> kb;
          const rem = num & ((ONE << kb) - ONE);
          const half = ONE << BigInt(k - 1);
          if (rem > half || (rem === half && (q & ONE) !== ZERO)) q += ONE;
          const s = q.toString();
          if (prec === 0) pushCopy(s);
          else if (s.length <= prec) {
            pushCopy("0.");
            pushZero(prec - s.length);
            pushCopy(s);
          } else {
            const split = s.length - prec;
            pushCopy(s.slice(0, split) + "." + s.slice(split));
          }
        }
      }
    }
  } else if (mode === 1) {
    const minPrec = param;
    const dk = mag === 0 ? ["0", 1] : shortestFn(mag);
    const digits = dk[0];
    const k = dk[1];
    if (k <= 0) {
      pushCopy("0.");
      pushZero(-k);
      pushCopy(digits);
    } else if (k >= digits.length) {
      pushCopy(digits);
      pushZero(k - digits.length);
      if (minPrec > 0) {
        pushCopy(".");
        pushZero(minPrec);
      }
    } else {
      pushCopy(digits.slice(0, k) + "." + digits.slice(k));
    }
  } else if (mode === 4 || mode === 5) {
    const eChar = mode === 5 ? "E" : "e";
    const dk = mag === 0 ? ["0", 1] : shortestFn(mag);
    const digits = dk[0];
    const k = dk[1];
    const mantStr = digits.length === 1 ? digits : digits[0] + "." + digits.slice(1);
    pushCopy(mantStr + eChar + (k - 1));
  } else {
    const eChar = mode === 3 ? "E" : "e";
    const prec = param;
    if (mag === 0) {
      if (prec === 0) pushCopy("0" + eChar + "0");
      else {
        pushCopy("0.");
        pushZero(prec);
        pushCopy(eChar + "0");
      }
    } else {
      const decomp = globalThis.__rt._f64_decomp(mag);
      const mant = decomp[0];
      const exp2 = decomp[1];
      let e10 = Math.floor(Math.log10(mag));
      const cmpPow10 = (p) => {
        let lhs = mant;
        let rhs = ONE;
        if (exp2 >= 0) lhs <<= BigInt(exp2);
        else rhs <<= BigInt(-exp2);
        if (p >= 0) rhs *= TEN ** BigInt(p);
        else lhs *= TEN ** BigInt(-p);
        return lhs < rhs ? -1 : (lhs > rhs ? 1 : 0);
      };
      while (cmpPow10(e10) < 0) e10 -= 1;
      while (cmpPow10(e10 + 1) >= 0) e10 += 1;
      const p = prec - e10;
      const shift = exp2 < 0 ? -exp2 : 0;
      let extraZeros = 0;
      let effP = p;
      if (effP > shift) {
        extraZeros = effP - shift;
        effP = shift;
      }
      let num = mant;
      let den = ONE;
      if (effP >= 0) num *= TEN ** BigInt(effP);
      else den *= TEN ** BigInt(-effP);
      if (exp2 >= 0) num <<= BigInt(exp2);
      else den <<= BigInt(-exp2);
      let q = num / den;
      const rem = num % den;
      const cmp = rem * TWO;
      if (cmp > den || (cmp === den && (q & ONE) !== ZERO)) q += ONE;
      let s = q.toString();
      if (s.length + extraZeros > prec + 1) {
        e10 += 1;
        if (extraZeros > 0) extraZeros -= 1;
        else s = s.slice(0, -1);
      }
      if (prec === 0) {
        pushCopy(s + eChar + e10);
      } else {
        pushCopy(s.length === 1 ? s + "." : s[0] + "." + s.slice(1));
        pushZero(extraZeros);
        pushCopy(eChar + e10);
      }
    }
  }
  mbuf[moff + 1] = np;
};

globalThis.__rt.mires_fmt_f64_parts = (val, mode, param, forceSign, outPtr, metaPtr) =>
  globalThis.__rt._fmt_float_core(val, mode, param, forceSign, outPtr, metaPtr, globalThis.__rt._f64_shortest_dk);

globalThis.__rt.mires_fmt_f32_parts = (val, mode, param, forceSign, outPtr, metaPtr) =>
  globalThis.__rt._fmt_float_core(val, mode, param, forceSign, outPtr, metaPtr, globalThis.__rt._f32_shortest_dk);

globalThis.__rt.mires_fmt_float_parts = (val, isF32, mode, param, forceSign, outPtr, metaPtr) =>
  globalThis.__rt._fmt_float_core(
    val,
    mode,
    param,
    forceSign,
    outPtr,
    metaPtr,
    isF32 ? globalThis.__rt._f32_shortest_dk : globalThis.__rt._f64_shortest_dk,
  );

// Host-delegated Rust dec2flt (`<f64 as FromStr>::from_str` & `<f32 as FromStr>::from_str`).
// Strict Rust Float EBNF grammar (ASCII-only, no whitespace, no underscores, no 0x).
// Returns `undefined` on invalid/empty input; otherwise the exact IEEE-754 float.
globalThis.__rt._flt_re = /^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[iI][nN][fF](?:[iI][nN][iI][tT][yY])?|[nN][aA][nN])$/;

globalThis.__rt._parse_flt_special = (s) => {
  let i = 0;
  let neg = false;
  const c0 = s.charCodeAt(0);
  if (c0 === 45) {
    neg = true;
    i = 1;
  } else if (c0 === 43) {
    i = 1;
  }
  const c = s.charCodeAt(i);
  if (c === 105 || c === 73) return neg ? -Infinity : Infinity;
  if (c === 110 || c === 78) {
    const dv = globalThis.__rt._num_dv;
    dv.setUint32(0, neg ? 0xfff80000 : 0x7ff80000, false);
    dv.setUint32(4, 0, false);
    return dv.getFloat64(0, false);
  }
  return null;
};

globalThis.__rt.parse_f64 = (s) => {
  if (!globalThis.__rt._flt_re.test(s)) return undefined;
  const sp = globalThis.__rt._parse_flt_special(s);
  if (sp !== null) return sp;
  return Number(s);
};

globalThis.__rt._cmp_dec_to_pow2 = (s, mant, exp2) => {
  const TEN = BigInt("10");
  let i = 0;
  const n = s.length;
  if (s.charCodeAt(0) === 43 || s.charCodeAt(0) === 45) i = 1;
  let expAt = s.indexOf("e", i);
  if (expAt < 0) expAt = s.indexOf("E", i);
  let exp10 = 0;
  if (expAt >= 0) {
    const parsedExp = Number(s.slice(expAt + 1));
    if (!Number.isFinite(parsedExp) || parsedExp > 1000000) exp10 = 1000000;
    else if (parsedExp < -1000000) exp10 = -1000000;
    else exp10 = parsedExp;
  } else {
    expAt = n;
  }
  let sig = "";
  let seenDot = false;
  let fracCount = 0;
  let droppedRight = 0;
  let sticky = false;
  for (let j = i; j < expAt; j++) {
    const ch = s.charCodeAt(j);
    if (ch === 46) {
      seenDot = true;
      continue;
    }
    if (sig.length === 0 && ch === 48) {
      if (seenDot) fracCount += 1;
      continue;
    }
    if (sig.length < 200) {
      sig += s[j];
      if (seenDot) fracCount += 1;
    } else {
      if (!seenDot) droppedRight += 1;
      if (ch !== 48) sticky = true;
    }
  }
  if (sig.length === 0) return -1;
  let p10 = exp10 - fracCount + droppedRight;
  while (sig.length > 1 && sig.charCodeAt(sig.length - 1) === 48) {
    sig = sig.slice(0, -1);
    p10 += 1;
  }
  const mag10 = sig.length + p10;
  if (mag10 > 50) return 1;
  if (mag10 < -60) return -1;
  let lhs = BigInt(sig);
  let rhs = mant;
  if (p10 >= 0) lhs *= TEN ** BigInt(p10);
  else rhs *= TEN ** BigInt(-p10);
  if (exp2 >= 0) rhs <<= BigInt(exp2);
  else lhs <<= BigInt(-exp2);
  if (lhs < rhs) return -1;
  if (lhs > rhs) return 1;
  return sticky ? 1 : 0;
};

globalThis.__rt.parse_f32 = (s) => {
  if (!globalThis.__rt._flt_re.test(s)) return undefined;
  const sp = globalThis.__rt._parse_flt_special(s);
  if (sp !== null) return sp;
  const d = Number(s);
  const f = Math.fround(d);
  if (d === 0 || !Number.isFinite(d)) return f;
  const neg = d < 0;
  const mag = neg ? -d : d;
  const dv = globalThis.__rt._num_dv;
  dv.setFloat64(0, mag, false);
  const hi = dv.getUint32(0, false);
  const lo = dv.getUint32(4, false);
  const exp64 = (hi >>> 20) & 0x7ff;
  if (exp64 < 873 || exp64 > 1150) return f;
  let mant;
  if (exp64 >= 897) {
    if ((lo & 0x1fffffff) !== 0x10000000) return f;
    mant = (BigInt(0x100000 | (hi & 0xfffff)) << BigInt("32")) | BigInt(lo);
  } else {
    const bit = 925 - exp64;
    const ONE = BigInt("1");
    mant = (BigInt(0x100000 | (hi & 0xfffff)) << BigInt("32")) | BigInt(lo);
    if ((mant & ((ONE << BigInt(bit + 1)) - ONE)) !== (ONE << BigInt(bit))) return f;
  }
  const cmp = globalThis.__rt._cmp_dec_to_pow2(s, mant, exp64 - 1075);
  if (cmp === 0) return f;
  const fmag = neg ? -f : f;
  if (cmp < 0 && fmag <= mag) return f;
  if (cmp > 0 && fmag >= mag) return f;
  dv.setFloat32(0, fmag, false);
  const u32 = dv.getUint32(0, false);
  dv.setUint32(0, cmp < 0 ? u32 - 1 : u32 + 1, false);
  const adj = dv.getFloat32(0, false);
  return neg ? -adj : adj;
};

// Exact IEEE-754 `scalbn`/`scalbnf`/`ilogb`/`ilogbf` (called by `core::num::imp::libm`).
// Down-scaling uses 2^-969 (2^(-1022+53)) so any normal >= 2^-53 stays normal across
// intermediate steps and any smaller value underflows directly to signed 0 without
// double rounding.
globalThis.__rt.scalbn = (x, n) => {
  n |= 0;
  if (n === 0 || x === 0 || !Number.isFinite(x)) return x;
  if (n > 1023) {
    x *= 8.98846567431158e+307; // 2^1023
    n -= 1023;
    if (n > 1023) {
      x *= 8.98846567431158e+307;
      n -= 1023;
      if (n > 1023) n = 1023;
    }
  } else if (n < -1022) {
    x *= 2.0041683600089728e-292; // 2^-969
    n += 969;
    if (n < -1022) {
      x *= 2.0041683600089728e-292;
      n += 969;
      if (n < -1022) n = -1022;
    }
  }
  return x * Math.pow(2, n);
};

globalThis.__rt.scalbnf = (x, n) => {
  n |= 0;
  if (n === 0 || x === 0 || !Number.isFinite(x)) return Math.fround(x);
  return Math.fround(x * Math.pow(2, n > 300 ? 300 : n < -300 ? -300 : n));
};

globalThis.__rt.ilogb = (x) => {
  const mag = Math.abs(x);
  if (mag === 0) return -2147483648;
  if (!Number.isFinite(mag)) return 2147483647;
  const dv = globalThis.__rt._num_dv;
  dv.setFloat64(0, mag, false);
  const hi = dv.getUint32(0, false);
  const exp = (hi >>> 20) & 0x7ff;
  if (exp !== 0) return (exp - 1023) | 0;
  const fracHi = hi & 0xfffff;
  if (fracHi !== 0) return (-1011 - Math.clz32(fracHi)) | 0;
  return (-1043 - Math.clz32(dv.getUint32(4, false))) | 0;
};

globalThis.__rt.ilogbf = (x) => globalThis.__rt.ilogb(Math.fround(x));


globalThis.__rt._tv_ctors = [Uint8Array,Int8Array,Uint16Array,Int16Array,Uint32Array,Int32Array,Float32Array,Float64Array];

// Allocation provides a byte layout before the element type is known. Keep
// ownership and retyping metadata on the backing storage so aliases see the
// same layout and can detect use after free.
globalThis.__rt._blocks = {
  get: (buf) => (buf != null ? buf[_blk] : undefined),
  has: (buf) => buf != null && buf[_blk] !== undefined,
  set(buf, meta) { buf[_blk] = meta; return this; },
  delete: (buf) => {
    if (buf == null || buf[_blk] === undefined) return false;
    buf[_blk] = undefined;
    return true;
  },
};
const _blk = Symbol("mires.blk");
globalThis.__rt._blk = typeof _blk === "symbol" ? _blk : Symbol("mires.blk");
// Mark freed buffers directly via a symbol property instead of a WeakSet:
// a WeakSet insert per free cost allocation-heavy programs ~1/3 of runtime.
globalThis.__rt._freed = Symbol("mires.freed");
let _has_freed_ta = false;
globalThis.__rt._retyped = Symbol("mires.retyped");
let _has_retyped = false;
let _has_typed_blocks = false;
// Stack arrays reached through `MaybeUninit<u8>` need the same one-time scale
// bookkeeping without becoming heap blocks. In particular, `_put` must not
// attach heap ownership metadata to values stored in sort scratch space.
globalThis.__rt._uninit_blocks = new WeakMap();

globalThis.__rt._blk_get = (buf) => (buf != null ? buf[_blk] : undefined);

// _heap_block(buf): the block record for a buffer, or undefined if it is not
// one. A freed block is a refusal rather than a miss: the mistake is worth
// naming.
globalThis.__rt._heap_block = (buf) => {
  const block = globalThis.__rt._blk_get(buf);
  if (block !== undefined) return block;
  if (buf != null && buf[globalThis.__rt._freed] === true) {
    throw __rt.abort_error(new Error(
      "mires: this pointer names a heap block that has been freed",
    ));
  }
  return undefined;
};

// _retype(p, block, size, mk): the heap arm of `unscale`.
//
// Asking for the size the block already holds is the common case and is free --
// `RawVecInner` stores its buffer as a `*mut u8` and casts it back on every
// single access, so this runs once per element read. Asking for a *different*
// size is the retype, and it is allowed only while the block is fresh, only
// from an offset that lands on an element. Uninitialized trailing bytes remain
// outside the complete-element view; the allocation retains its full byte size.
// Zeroed partial elements stay unsupported because their byte values need storage.
// Split-region `(typed prefix + trailing byte metadata)` heap allocations
// (e.g. `hashbrown::raw::RawTable<T>` where `[pad .. ctrl_offset)` holds typed
// buckets `T` and `[ctrl_offset .. end)` holds 1-byte control tags).
// Only activates when `[0 .. splitEnd)` is provably unwritten (`undefined`) and
// `[splitEnd .. raw.length)` already holds written byte metadata, preserving
// fail-closed refusal on ordinary retypes (`guard_heap_retype`, `367`, `370`).
globalThis.__rt._rg = 1;
globalThis.__rt._pod_reinterp = { on: false };
globalThis.__rt._set_pod_reinterp = (flag) => { globalThis.__rt._pod_reinterp.on = !!flag; };
globalThis.__rt._region_of = null;
globalThis.__rt._region_find_at = (block, byteOff) => {
  const regs = block.regions;
  if (regs === undefined) return undefined;
  for (let i = 0; i < regs.length; i++) {
    const r = regs[i];
    if (byteOff >= r.start && byteOff < r.end) return r;
  }
  return undefined;
};
globalThis.__rt._region_dealloc = (block, active) => {
  const regs = block.regions;
  for (let i = 0; i < regs.length; i++) {
    const rb = regs[i].buf;
    if (rb !== active && rb !== block.raw) {
      if (Array.isArray(rb)) rb.length = 0;
      else _has_freed_ta = true;
      rb[globalThis.__rt._freed] = true;
      if (_has_minted_addrs && globalThis.__rt._addrs.has(rb)) globalThis.__rt._addr_release(rb);
    }
  }
  block.regions = undefined;
};

// _region_get_or_create(block, raw, byteOff, size, kind, cl, ind1, minBytes):
// Multi-region mixed-width heap block allocator & lookup (supports `ThinBox`,
// upward/downward bump arenas like `bumpalo`, `ThinVec`, `RawTable`, emptied
// buffer reuse, and fully-initialized POD scalar reinterpretation).
globalThis.__rt._region_get_or_create = (block, raw, byteOff, size, kind, cl, ind1, minBytes, sv) => {
  if (
    block.fresh || block.zeroed || block.uninit || block.hdr !== undefined ||
    typeof byteOff !== "number" || byteOff < 0 || byteOff > block.bytes || size < 1
  ) {
    return undefined;
  }
  const reqMin = minBytes !== undefined ? minBytes : size;
  if (byteOff + reqMin > block.bytes) return undefined;
  const active = block.typed !== undefined ? block.typed : raw;
  const mkReg = (start, end, byteBase, es, buf, rCl, rSk, rInd1) =>
    ({ start, end, byteBase, es, buf, addrBuf: active, block, cl: rCl, sk: rSk, ind1: rInd1 });
  let regs = block.regions;
  let splitReg = null;
  if (regs === undefined) {
    const es = block.es;
    regs = [];
    if (Array.isArray(active)) {
      const len = active.length;
      for (let i = 0; i < len;) {
        while (i < len && active[i] === undefined) i++;
        if (i >= len) break;
        const s = i;
        while (i < len && active[i] !== undefined) i++;
        regs.push(mkReg(s * es, i * es, 0, es, active, block.cl, block.sk, !!block.ind1));
      }
    } else if (ArrayBuffer.isView(active)) {
      regs.push(mkReg(0, active.length * es, 0, es, active, block.cl, block.sk, false));
    }
    if (block.split !== undefined) {
      const sp = block.split;
      splitReg = mkReg(sp.pad, sp.end, sp.pad, sp.es, sp.buf, sp.cl, sp.es === 1 ? "u8" : undefined, false);
      let ins = regs.length;
      for (let k = 0; k < regs.length; k++) {
        if (regs[k].start >= splitReg.start) { ins = k; break; }
      }
      regs.splice(ins, 0, splitReg);
    }
  }
  if (regs.length === 0 && byteOff < block.es) return undefined;
  const reqEnd = byteOff + (reqMin > 0 ? reqMin : size);
  for (let i = 0; i < regs.length; i++) {
    const r = regs[i];
    if (byteOff >= r.start && (byteOff < r.end || (byteOff === r.end && reqMin === 0))) {
      if (
        r.es === size &&
        (byteOff - r.byteBase) % size === 0 &&
        (kind === undefined || r.sk === undefined || r.sk === kind) &&
        (!ind1 || r.ind1 || r.es === 1)
      ) {
        if (cl !== undefined && r.cl === undefined) {
          r.cl = cl;
          if (r === splitReg && block.split.cl === undefined) block.split.cl = cl;
        }
        if (kind !== undefined && r.sk === undefined) r.sk = kind;
        if (ind1) r.ind1 = true;
        return { $b: r.buf, $o: (byteOff - r.byteBase) / size };
      }
    }
    if (r.end <= byteOff || r.start >= reqEnd) continue;
    // Overlap between existing region `r` and `[byteOff, reqEnd)`:
    // 1. Check whether every overlapping slot in `r` is unwritten (`undefined`).
    if (Array.isArray(r.buf)) {
      const ovLo = Math.max(0, Math.floor((Math.max(byteOff, r.start) - r.byteBase) / r.es));
      const ovHi = Math.min(r.buf.length, Math.ceil((Math.min(reqEnd, r.end) - r.byteBase) / r.es));
      let anyWritten = false;
      for (let k = ovLo; k < ovHi; k++) {
        if (r.buf[k] !== undefined) { anyWritten = true; break; }
      }
      if (!anyWritten) {
        const rStartIdx = Math.floor((r.start - r.byteBase) / r.es);
        const rEndIdx = Math.ceil((r.end - r.byteBase) / r.es);
        let leftHi = ovLo;
        while (leftHi > rStartIdx && r.buf[leftHi - 1] === undefined) leftHi--;
        let rightLo = ovHi;
        while (rightLo < rEndIdx && r.buf[rightLo] === undefined) rightLo++;
        const hasLeft = leftHi > rStartIdx;
        const hasRight = rightLo < rEndIdx;
        if (!hasLeft && !hasRight) { regs.splice(i--, 1); continue; }
        if (hasLeft && !hasRight) { r.end = r.byteBase + leftHi * r.es; continue; }
        if (!hasLeft) { r.start = r.byteBase + rightLo * r.es; continue; }
        const rightReg = mkReg(r.byteBase + rightLo * r.es, r.end, r.byteBase, r.es, r.buf, r.cl, r.sk, r.ind1);
        r.end = r.byteBase + leftHi * r.es;
        regs.splice(i + 1, 0, rightReg);
        continue;
      }
    }
    // 2. Written overlap: allow POD scalar byte reinterpretation ONLY when every overlapping
    //    element in the existing scalar region is initialized (`allDefined`), keeping partially
    //    initialized retypes (such as `guard_heap_retype`) fail-closed.
    if (
      size > 1 && kind !== undefined && r.sk !== undefined &&
      byteOff >= r.start && reqEnd <= r.end &&
      sv !== undefined &&
      globalThis.__rt._bv !== null && globalThis.__rt._bv.region_scalar !== undefined &&
      (ArrayBuffer.isView(r.buf) || globalThis.__rt._pod_reinterp.on || (globalThis.__rt._w2 !== null && globalThis.__rt._w2.pod_reinterpret))
    ) {
      let allDefined = true;
      if (Array.isArray(r.buf)) {
        const sIdx = Math.floor((byteOff - r.byteBase) / r.es);
        const eIdx = Math.ceil((reqEnd - r.byteBase) / r.es);
        for (let k = sIdx; k < eIdx; k++) {
          if (r.buf[k] === undefined) { allDefined = false; break; }
        }
      }
      if (allDefined) return globalThis.__rt._bv.region_scalar(r, byteOff, size, kind, sv);
    }
    return undefined;
  }
  // No written overlap! Carve a new disjoint region up to the next region's start.
  let maxEnd = block.bytes;
  let insertAt = regs.length;
  for (let i = 0; i < regs.length; i++) {
    if (regs[i].start >= byteOff) { maxEnd = regs[i].start; insertAt = i; break; }
  }
  if (byteOff + reqMin > maxEnd) return undefined;
  const count = Math.floor((maxEnd - byteOff) / size);
  if (count <= 0 && reqMin > 0) return undefined;
  if (globalThis.__rt._region_of === null) globalThis.__rt._region_of = new WeakMap();
  if (splitReg !== null) {
    globalThis.__rt._region_of.set(splitReg.buf, splitReg);
    if (globalThis.__rt._split_of !== null) globalThis.__rt._split_of.delete(splitReg.buf);
    block.split = undefined;
  }
  if (block.regions === undefined) block.regions = regs;
  const buf = _tag_view(globalThis.__rt._mk_arr(count));
  const reg = mkReg(byteOff, byteOff + count * size, byteOff, size, buf, cl, kind, !!ind1);
  regs.splice(insertAt, 0, reg);
  globalThis.__rt._region_of.set(buf, reg);
  _has_exotic_blocks = true;
  return { $b: buf, $o: 0 };
};

globalThis.__rt._region_byte = (block, off, len, create) => {
  if (
    block.fresh || block.zeroed || block.uninit || block.hdr !== undefined ||
    typeof off !== "number" || off < 0 || off + len > block.bytes
  ) {
    return undefined;
  }
  const regs = block.regions;
  if (regs !== undefined) {
    for (let i = 0; i < regs.length; i++) {
      const r = regs[i];
      if (r.es === 1 && !r.ind1 && off >= r.start && off + len <= r.end) return r;
    }
  }
  if (!create) return undefined;
  const active = block.typed !== undefined ? block.typed : block.raw;
  if (active === undefined) return undefined;
  const slot = globalThis.__rt._region_get_or_create(block, active, off, 1, "u8", undefined, false, len);
  return slot !== undefined ? globalThis.__rt._region_find_at(block, off) : undefined;
};

globalThis.__rt._split_of = null;
globalThis.__rt._split_init = (raw, block, off, size, cl, minSpan) => {
  // Header + typed tail split (e.g. `thin_vec::ThinVec<T>`):
  // `raw[0]` holds a single `block.es`-byte header at `[0 .. block.es)`, and
  // `[off .. end)` (`off >= block.es`, all `raw[1..]` unwritten) holds `size`-byte elements.
  if (block.es > 1) {
    if (
      block.fresh ||
      block.zeroed ||
      block.uninit ||
      block.hdr !== undefined ||
      block.split !== undefined ||
      !Array.isArray(raw) ||
      typeof off !== "number" ||
      off < block.es ||
      off > block.bytes ||
      size < 1
    ) {
      return undefined;
    }
    for (let i = 1; i < raw.length; i++) {
      if (raw[i] !== undefined) return undefined;
    }
    const pad = size === 1 ? block.es : off;
    const count = Math.floor((block.bytes - pad) / size);
    const buf = _tag_view(globalThis.__rt._mk_arr(count));
    const rawBuf = block.raw !== undefined ? block.raw : raw;
    const sp = { buf, es: size, pad, end: pad + count * size, raw: rawBuf, block, cl, tail: true };
    block.split = sp;
    if (globalThis.__rt._split_of === null) globalThis.__rt._split_of = new WeakMap();
    globalThis.__rt._split_of.set(buf, sp);
    return sp;
  }
  if (
    block.fresh ||
    block.es !== 1 ||
    block.zeroed ||
    block.uninit ||
    block.typed !== undefined ||
    block.hdr !== undefined ||
    !Array.isArray(raw) ||
    typeof off !== "number" ||
    off < 0 ||
    size < 1
  ) {
    return undefined;
  }
  const startScan = off + minSpan;
  if (startScan > raw.length) return undefined;
  for (let i = 0; i < startScan; i++) {
    if (raw[i] !== undefined) return undefined;
  }
  let splitEnd = startScan;
  while (splitEnd < raw.length && raw[splitEnd] === undefined) splitEnd++;
  if (splitEnd >= raw.length || splitEnd < size || (splitEnd - off) % size !== 0) {
    return undefined;
  }
  const count = Math.floor(splitEnd / size);
  const pad = splitEnd - count * size;
  if (count <= 0 || off < pad) return undefined;
  const buf = _tag_view(globalThis.__rt._mk_arr(count));
  const sp = { buf, es: size, pad, end: splitEnd, raw, block, cl };
  block.split = sp;
  if (globalThis.__rt._split_of === null) globalThis.__rt._split_of = new WeakMap();
  globalThis.__rt._split_of.set(buf, sp);
  return sp;
};

globalThis.__rt._split_tail_byte = (block, off, len, create) => {
  if (
    block.es <= 1 ||
    block.fresh ||
    block.zeroed ||
    block.uninit ||
    block.hdr !== undefined ||
    typeof off !== "number" ||
    off < block.es ||
    off + len > block.bytes
  ) {
    return undefined;
  }
  if (block.split !== undefined) {
    const sp = block.split;
    if (sp.tail === true && sp.es === 1 && off >= sp.pad && off + len <= sp.end) return sp;
    return undefined;
  }
  if (!create) return undefined;
  const active = block.typed !== undefined ? block.typed : block.raw;
  if (active === undefined) return undefined;
  return globalThis.__rt._split_init(active, block, block.es, 1, undefined, 0);
};

globalThis.__rt._split_copy_pair = (dst, src, count) => {
  if (
    globalThis.__rt._split_of === null ||
    dst === null || src === null ||
    typeof dst !== "object" || typeof src !== "object" ||
    dst.$s !== undefined || src.$s !== undefined ||
    typeof dst.$o !== "number" || typeof src.$o !== "number"
  ) {
    return undefined;
  }
  const sBlk = globalThis.__rt._blk_get(src.$b);
  if (sBlk === undefined || sBlk.split === undefined) return undefined;
  const sp = sBlk.split;
  if (
    src.$o < sp.pad ||
    src.$o + count > sp.end ||
    count % sp.es !== 0 ||
    (src.$o - sp.pad) % sp.es !== 0
  ) {
    return undefined;
  }
  const dBlk = globalThis.__rt._blk_get(dst.$b);
  if (dBlk === undefined || dBlk.es !== 1 || dBlk.typed !== undefined || dBlk.hdr !== undefined) {
    return undefined;
  }
  let dp = dBlk.split;
  if (dp === undefined) {
    dp = globalThis.__rt._split_init(dst.$b, dBlk, dst.$o, sp.es, sp.cl, count);
    if (dp === undefined) return undefined;
  }
  if (
    dp.es !== sp.es ||
    dst.$o < dp.pad ||
    dst.$o + count > dp.end ||
    (dst.$o - dp.pad) % dp.es !== 0
  ) {
    return undefined;
  }
  return {
    dst: { $b: dp.buf, $o: (dst.$o - dp.pad) / dp.es },
    src: { $b: sp.buf, $o: (src.$o - sp.pad) / sp.es },
    count: count / sp.es,
    cl: sp.cl,
  };
};

// Sentinel collapsing to `null` whenever none of `alloc`, `alloc_zeroed`, or
// `unscale_uninit` is reachable, pruning fresh/zeroed heap retype paths.
globalThis.__rt._fresh_blks = 1;
globalThis.__rt._retype = (p, block, size, mk, kind, cl, sv) => {
  const raw = globalThis.__rt._bv !== null ? globalThis.__rt._bv.unwrap_buf(p.$b) : p.$b;
  const fromBv = raw !== p.$b;
  const isRaw = block.typed !== undefined && raw !== block.typed;
  const active = block.typed !== undefined ? block.typed : raw;
  const same = block.es === size && block.regions === undefined;
  if (same && (globalThis.__rt._fresh_blks === null || !(block.fresh && block.zeroed))) {
    if (cl !== undefined && block.cl === undefined) block.cl = cl;
    if (isRaw || fromBv || (globalThis.__rt._bv === null && size > 1 && p.$o !== 0)) {
      if (size > 1 && p.$o !== 0) {
        if (p.$o % size !== 0) {
          return {
            $b: globalThis.__rt._unscale_refuse_view(
              active,
              p.$o,
              size,
              size,
              false,
              "mires: byte offset " + p.$o + " is not a multiple of " + size + ", so it does not name an element",
            ),
            $o: 0,
          };
        }
        return { $b: active, $o: p.$o / size };
      }
      return { $b: active, $o: p.$o };
    }
    return p;
  }
  if (!same) {
    if (globalThis.__rt._fresh_blks === null || !block.fresh) {
      if (globalThis.__rt._blocks !== null) {
        if (!fromBv && block.es === 1 && size > 1 && typeof p.$o === "number" && block.regions === undefined) {
          if (block.split !== undefined) {
            const sp = block.split;
            if (sp.es === size && p.$o >= sp.pad && p.$o <= sp.end && (p.$o - sp.pad) % size === 0) {
              if (cl !== undefined && sp.cl === undefined) sp.cl = cl;
              return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
            }
          } else if (p.$o >= size) {
            const sp = globalThis.__rt._split_init(raw, block, p.$o, size, cl, 0);
            if (sp !== undefined) {
              return { $b: sp.buf, $o: (p.$o - sp.pad) / size };
            }
          }
        }
        if (block.es > 1 && size >= 1 && typeof p.$o === "number" && block.regions === undefined) {
          const byteOff = (fromBv || isRaw || p.$s !== undefined) ? p.$o : p.$o * block.es;
          if (block.split !== undefined && block.split.tail === true) {
            const sp = block.split;
            if (sp.es === size && byteOff >= sp.pad && byteOff <= sp.end && (byteOff - sp.pad) % size === 0) {
              if (cl !== undefined && sp.cl === undefined) sp.cl = cl;
              return { $b: sp.buf, $o: (byteOff - sp.pad) / size };
            }
          } else if (block.split === undefined && byteOff >= block.es) {
            const sp = globalThis.__rt._split_init(active, block, byteOff, size, cl, 0);
            if (sp !== undefined) {
              return { $b: sp.buf, $o: (byteOff - sp.pad) / size };
            }
          }
        }
      }
      if (globalThis.__rt._rg !== null && typeof p.$o === "number") {
        const byteOff = (fromBv || isRaw || p.$s !== undefined) ? p.$o : p.$o * block.es;
        const regSlot = globalThis.__rt._region_get_or_create(block, raw, byteOff, size, kind, cl, undefined, undefined, sv);
        if (regSlot !== undefined) return regSlot;
      }
      throw __rt.abort_error(new Error("mires: this heap block already holds " + block.es + "-byte elements, so it cannot be read as " + size + "-byte ones"));
    }
    if (globalThis.__rt._fresh_blks !== null && block.zeroed && block.bytes % size !== 0) throw __rt.abort_error(new Error("mires: a heap block of " + block.bytes + " bytes is not a whole number of " + size + "-byte elements"));
  }
  if (globalThis.__rt._fresh_blks !== null) {
    const byte_off = isRaw || fromBv ? p.$o : p.$o * block.es;
    if (byte_off % size !== 0) {
      if (!block.zeroed && byte_off > 0 && globalThis.__rt._rg !== null) {
        block.fresh = false;
        const regSlot = globalThis.__rt._region_get_or_create(block, raw, byte_off, size, kind, cl, undefined, undefined, sv);
        if (regSlot !== undefined) return regSlot;
        block.fresh = true;
      }
      throw __rt.abort_error(new Error("mires: byte offset " + byte_off + " is not a multiple of " + size + ", so it does not name an element"));
    }
    if (block.zeroed && typeof mk !== "function") {
      throw __rt.abort_error(new Error("mires: a zeroed heap block cannot be read as " + size + "-byte elements, because this backend cannot spell a zero one"));
    }
    const length = Math.floor(block.bytes / size);
    // Zeroed TypedArray backing (`alloc_zeroed` -> `Uint8Array`):
    // - For POD scalar targets >= 64 bytes, create a zero-copy TypedArray over the same OS-zeroed
    //   ArrayBuffer (O(1), zero fill loop, live byte aliasing).
    // - For non-TypedArray targets (or small < 64B blocks or 1-byte non-zero values like `bool`),
    //   materialize a JS Array and mark `raw[_retyped] = true` so byte reads/writes still fail closed.
    if (ArrayBuffer.isView(raw)) {
      if (same && block.zeroed && raw instanceof Uint8Array && kind === "u8") {
        block.sk = "u8";
        if (cl !== undefined) block.cl = cl;
        block.fresh = false;
        block.zeroed = false;
        return fromBv ? { $b: raw, $o: byte_off } : p;
      }
      const Ctor = block.zeroed && raw instanceof Uint8Array && kind !== undefined &&
          (same ? kind === "i8" : (block.bytes >= 64 && globalThis.__rt._is_le))
        ? globalThis.__rt._pod_ta_ctor(kind)
        : null;
      if (Ctor !== null) {
        const typed = new Ctor(raw.buffer, raw.byteOffset, length);
        block.raw = raw; block.typed = typed; block.es = size;
        _has_typed_blocks = true;
        block.sk = kind;
        if (cl !== undefined) block.cl = cl;
        block.fresh = false;
        block.zeroed = false;
        if (globalThis.__rt._uninit_blocks !== null && block.uninit) {
          globalThis.__rt._uninit_blocks.set(typed, block);
        } else {
          typed[_blk] = block;
          if (_has_minted_addrs) {
            const base = globalThis.__rt._addrs.get(raw);
            if (base !== undefined) {
              globalThis.__rt._addrs.set(typed, base);
              const k = globalThis.__rt._addrHeap.get(raw);
              if (k !== undefined) { globalThis.__rt._addrHeap.set(typed, k); globalThis.__rt._addrHeap.delete(raw); }
            }
          }
        }
        return { $b: typed, $o: byte_off / size };
      }
      const typed = globalThis.__rt._mk_arr(length);
      raw[globalThis.__rt._retyped] = true;
      _has_retyped = true;
      block.raw = raw; block.typed = typed; block.es = size;
      _has_typed_blocks = true;
      if (kind !== undefined) block.sk = kind;
      if (cl !== undefined) block.cl = cl;
      if (globalThis.__rt._uninit_blocks !== null && block.uninit) {
        globalThis.__rt._uninit_blocks.set(typed, block);
      } else {
        typed[_blk] = block;
        if (_has_minted_addrs) {
          const base = globalThis.__rt._addrs.get(raw);
          if (base !== undefined) {
            globalThis.__rt._addrs.set(typed, base);
            const k = globalThis.__rt._addrHeap.get(raw);
            if (k !== undefined) { globalThis.__rt._addrHeap.set(typed, k); globalThis.__rt._addrHeap.delete(raw); }
          }
        }
      }
      block.fresh = false;
      if (block.zeroed) {
        for (let i = 0; i < length; i++) {
          const v = mk();
          typed[i] = v;
          if (v !== null && typeof v === "object" && !block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(v, { $b: typed, $o: i });
        }
      } else if (block.bytes === size && mk != null) {
        const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
        if (shell !== null && typeof shell === "object") {
          typed[0] = shell;
          if (!block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(shell, { $b: typed, $o: 0 });
        }
      }
      return { $b: typed, $o: byte_off / size };
    }
    let target = active;
    if (!same) {
      if (globalThis.__rt._bv === null) {
        if (length <= raw.length) raw.length = length;
        else for (let i = raw.length; i < length; i++) raw.push(undefined);
        block.es = size;
        if (kind !== undefined) block.sk = kind;
        if (cl !== undefined) block.cl = cl;
        target = raw;
        if (!block.zeroed && block.bytes === size && mk != null) {
          const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
          if (shell !== null && typeof shell === "object") {
            raw[0] = shell;
            if (!block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(shell, { $b: raw, $o: 0 });
          }
        }
      } else {
        const typed = globalThis.__rt._mk_arr(length);
        raw.length = 0;
        block.raw = raw; block.typed = typed; block.es = size;
        _has_typed_blocks = true;
        if (kind !== undefined) block.sk = kind;
        if (cl !== undefined) block.cl = cl;
        if (globalThis.__rt._uninit_blocks !== null && block.uninit) {
          globalThis.__rt._uninit_blocks.set(typed, block);
        } else {
          typed[_blk] = block;
          if (_has_minted_addrs) {
            const base = globalThis.__rt._addrs.get(raw);
            if (base !== undefined) {
              globalThis.__rt._addrs.set(typed, base);
              const k = globalThis.__rt._addrHeap.get(raw);
              if (k !== undefined) { globalThis.__rt._addrHeap.set(typed, k); globalThis.__rt._addrHeap.delete(raw); }
            }
          }
        }
        target = typed;
        if (!block.zeroed && block.bytes === size && mk != null) {
          const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
          if (shell !== null && typeof shell === "object") {
            typed[0] = shell;
            if (!block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(shell, { $b: typed, $o: 0 });
          }
        }
      }
    } else {
      if (cl !== undefined && block.cl === undefined) block.cl = cl;
      if (!block.zeroed && block.bytes === size && mk != null && target[0] === undefined) {
        const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
        if (shell !== null && typeof shell === "object") {
          target[0] = shell;
          if (!block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(shell, { $b: target, $o: 0 });
        }
      }
    }
    block.fresh = false;
    if (block.zeroed) {
      for (let i = 0; i < length; i++) {
        const v = mk();
        target[i] = v;
        if (v !== null && typeof v === "object" && !block.uninit && globalThis.__rt._boxes !== null) globalThis.__rt._boxes.set(v, { $b: target, $o: i });
      }
    }
    return !fromBv && !isRaw && (same || (globalThis.__rt._bv === null && byte_off === 0)) ? p : { $b: target, $o: byte_off / size };
  }
  return p;
};

// unscale_uninit(p, size, mk): the `MaybeUninit<u8>` storage form of
// `unscale`. Rust also uses aligned stack byte arrays as scratch storage and
// casts them to `MaybeUninit<T>`. The union at the source proves that no value
// is observed through the old element shape, so the array may acquire an
// element scale exactly once.
globalThis.__rt.unscale_uninit = (p, size, mk, cl) => {
  if (typeof p === "number" || p === null || typeof p !== "object" || p.$s !== undefined) {
    return globalThis.__rt.unscale(p, size, mk, cl);
  }
  const raw = globalThis.__rt._bv !== null && p.$b !== null && p.$b !== undefined
    ? globalThis.__rt._bv.unwrap_buf(p.$b)
    : p.$b;
  let block = globalThis.__rt._heap_block(raw);
  if (block === undefined) {
    if (!Array.isArray(raw) && !ArrayBuffer.isView(raw)) {
      throw __rt.abort_error(new Error(
        "mires: uninitialized storage does not have an array backing buffer",
      ));
    }
    block = globalThis.__rt._uninit_blocks.get(raw);
    if (block === undefined) {
      block = {
        bytes: raw.length,
        es: 1,
        fresh: true,
        zeroed: false,
        uninit: true,
      };
      globalThis.__rt._uninit_blocks.set(raw, block);
    }
  }
  return globalThis.__rt._retype(p, block, size, mk, undefined, cl);
};

// retype(p, size, mk): the fill half of `unscale`, for a cast that needs no
// re-keying because the element size did not change.
//
// The identity for every pointer that is not a **fresh zeroed heap block**. That
// block is the one case a same-size cast still has to act on: a block is born
// byte granular, so a one byte element is read at the size the block already
// has, and the zero bytes `alloc_zeroed` left are not the zero of every one byte
// type. `vec![false; n]` is the whole of it.
globalThis.__rt.retype = (p, size, mk) => {
  if (globalThis.__rt._blocks !== null && globalThis.__rt._fresh_blks !== null && p !== null && typeof p === "object" && p.$s === undefined) {
    const raw = globalThis.__rt._bv !== null && p.$b !== null && p.$b !== undefined
      ? globalThis.__rt._bv.unwrap_buf(p.$b)
      : p.$b;
    const block = globalThis.__rt._heap_block(raw);
    if (block !== undefined && block.fresh && block.zeroed) {
      return globalThis.__rt._retype(p, block, size, mk);
    }
  }
  return p;
};

// retype_rc(p, header_mk, tail_es, len): the block RESHAPE, which is what an
// `Rc<[T]>` or an `Arc<str>` allocates.
//
// Such a block is a header plus a run of elements -- `RcInner<[T]>` is
// `{ strong, weak, value: [T] }` -- and a JavaScript array holds one element
// type. So the block is laid out as
//
//   [ <the header record>, t0, t1, ..., t(len-1) ]
//
// element 0 being the header and the tail starting at index 1, and the side
// table remembers where the tail starts as `hdr`. Every `{ buf, off }` the
// pointer model already builds then works on the tail unchanged: it is an
// ordinary slice at offset 1.
//
// The fat pointer retains the start of the whole block and the tail metadata.
//
// TWO ARRIVAL STATES, because `alloc` reaches this from two directions:
//
//   * `allocate_for_slice` casts the fresh `*mut u8` to a `*mut T` FIRST, so the
//     block has already been uniformly retyped to `tail_es` and `p` is a slot
//     (or a fat slice) at offset 0;
//   * `allocate_for_ptr_in` goes through `with_metadata_of`, so the block is
//     still byte granular and `p` is the `*mut u8` it was allocated as.
//
// Both are accepted, and both are a reshape of a block nothing has written yet.
// That is the invariant, and it is CHECKED rather than assumed: the retype-once
// rule becomes "at most one uniform retype, plus at most one struct reshape
// while provably unwritten", and "provably unwritten" here means every element
// really is `undefined`.
globalThis.__rt.retype_rc = (p, header_mk, tail_es, len) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && typeof p === "number" && (p | 0) < 0) {
    return { $p: p >>> 0, $m: len };
  }
  if (p !== null && typeof p === "object" && p.$b !== null && typeof p.$b === "object" && "$b" in p.$b) {
    p = p.$b;
  }
  const fb = globalThis.__rt._extract_field_back(p);
  if (fb !== undefined && fb.$fp !== undefined && globalThis.__rt._boxes !== null && typeof fb.$fp === "object") {
    const fval = fb.$fp[fb.$fk];
    const fslot =
      fval !== null && fval !== undefined && typeof fval === "object"
        ? globalThis.__rt._boxes.get(fval)
        : undefined;
    if (fslot !== undefined && fslot.$f === 1 && fslot.$bo !== undefined && fslot.$bo === -fb.$bo) {
      let parentSlot = globalThis.__rt._boxes.get(fb.$fp);
      if (parentSlot === undefined) {
        const b = [fb.$fp];
        if (globalThis.__rt._boxed !== null) {
          globalThis.__rt._boxed.add(b);
          _has_boxed = true;
        }
        parentSlot = { $b: b, $o: 0 };
      }
      p = parentSlot;
    }
  }
  const unscaleP = (slot) =>
    slot !== null &&
    typeof slot === "object" &&
    slot.$s !== undefined &&
    typeof slot.$o === "number" &&
    slot.$s > 0 &&
    slot.$o % slot.$s === 0
      ? { $b: slot.$b, $o: slot.$o / slot.$s }
      : slot;
  let buf = p === null || typeof p !== "object" ? null : p.$b;
  while (buf !== null && buf !== undefined && typeof buf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(buf);
      if (u !== buf) {
        buf = u;
        continue;
      }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(buf);
      if (pv !== undefined) {
        buf = pv.buf;
        continue;
      }
    }
    if (globalThis.__rt._unscale_refuse_of !== null) {
      const ur = globalThis.__rt._unscale_refuse_of.get(buf);
      if (ur !== undefined) {
        const rawOff = typeof p.$o === "number" ? ur.off + p.$o * ur.size : ur.off;
        p = ur.origScale !== undefined
          ? { $b: ur.buf, $o: rawOff, $s: ur.origScale }
          : { $b: ur.buf, $o: rawOff };
        buf = ur.buf;
        continue;
      }
    }
    break;
  }
  if (buf === null || buf === undefined) {
    throw __rt.abort_error(new Error(
      "mires: a pointer with no buffer cannot be reshaped into a " +
        "header plus an unsized tail",
    ));
  }
  if (globalThis.__rt._blocks !== null) {
    const block = globalThis.__rt._heap_block(buf);
    if (block === undefined) {
      return { $p: unscaleP(p), $m: len };
    }
    const active = block.typed !== undefined ? block.typed : buf;
    // Already reshaped. `RcInner` is cast back out of its `*mut u8` more than
    // once on the way through `Rc::from_raw`-shaped code, and reshaping a block
    // twice would throw its header away.
    if (block.hdr !== undefined) {
      if (block.es !== tail_es) {
        throw __rt.abort_error(new Error(
          "mires: this heap block holds a tail of " + block.es +
            "-byte elements, so it cannot be read as one of " + tail_es +
            "-byte ones",
        ));
      }
      return { $p: { $b: active, $o: 0 }, $m: len };
    }
    // Sized `RcInner`/`ArcInner` already initialized in place (e.g. `Rc::from_raw(Rc::into_raw(rc))`
    // after unsizing `Rc<ZstWrap<[u32; 0]>> -> Rc<ZstWrap<[u32]>>`): keep the live record intact.
    if (!block.fresh && !block.zfill && !ArrayBuffer.isView(active)) {
      const up = unscaleP(p);
      const idx = typeof up.$o === "number" ? up.$o : 0;
      const existing = active[idx];
      if (existing !== null && existing !== undefined && typeof existing === "object") {
        return { $p: { $b: active, $o: idx }, $m: len };
      }
    }
    if (header_mk === null || header_mk === undefined) {
      throw __rt.abort_error(new Error(
        "mires: this backend cannot spell the header of a struct with " +
          "an unsized tail, so its block cannot be reshaped",
      ));
    }
    let target = active;
    if (
      ((block.zeroed && block.fresh) ||
        (block.zfill && block.es === 1 && Array.isArray(active) && active.every((e) => e === 0))) &&
      (ArrayBuffer.isView(active) || Array.isArray(active))
    ) {
      // Fresh `alloc_zeroed` byte buffer (or default `Allocator::allocate_zeroed` `alloc` +
      // full-block `write_bytes(0)`): convert to `[header, 0, ..., 0]` without rejecting the
      // zeroed bytes as user writes.
      block.zfill = false;
      const nextLen = tail_es === 0 ? 1 : 1 + len;
      target = globalThis.__rt._mk_arr(nextLen);
      for (let i = 1; i < nextLen; i++) target[i] = 0;
      if (active !== target) {
        if (ArrayBuffer.isView(active)) {
          active[globalThis.__rt._retyped] = true;
          _has_retyped = true;
        } else {
          active.length = 0;
        }
        target[_blk] = block;
        block.raw = active;
        block.typed = target;
        if (globalThis.__rt._addr_on_transfer !== null) {
          globalThis.__rt._addr_on_transfer(active, target, tail_es);
        }
      }
    } else if (ArrayBuffer.isView(active)) {
      throw __rt.abort_error(new Error(
        "mires: this heap block has already been typed as a numeric array, so it " +
          "cannot be reshaped into a header plus an unsized tail",
      ));
    } else {
      for (let i = 0; i < active.length; i++) {
        if (active[i] !== undefined) {
          throw __rt.abort_error(new Error(
            "mires: this heap block has already been written, so it " +
              "cannot be reshaped into a header plus an unsized tail",
          ));
        }
      }
      const nextLen = tail_es === 0 ? 1 : 1 + len;
      if (nextLen <= target.length) target.length = nextLen;
      else for (let i = target.length; i < nextLen; i++) target.push(undefined);
    }
    const hdr = header_mk();
    target[0] = hdr;
    block.es = tail_es;
    block.hdr = 1;
    block.fresh = false;
    const slot = { $b: target, $o: 0 };
    if (hdr !== null && typeof hdr === "object" && globalThis.__rt._boxes !== null) {
      globalThis.__rt._boxes.set(hdr, slot);
    }
    return { $p: slot, $m: len };
  }
  return { $p: unscaleP(p), $m: len };
};

// Unsized structs retain their metadata while crossing the raw/reference ABI.
// Remember the exact slot so a reborrow returns to the same allocation.
// Lazily initializes an indirect aggregate field of a `union` when switching
// variants via a sub-field write (e.g. `node.links.free.next = ...` in `hashlink`).
globalThis.__rt.union_field = (u, key, isArr) => {
  let v = Object.prototype.hasOwnProperty.call(u, key) ? u[key] : undefined;
  if (v === undefined) {
    for (const k in u) {
      if (k !== key && Object.prototype.hasOwnProperty.call(u, k)) {
        globalThis.__rt._set_prop(u, k, undefined);
      }
    }
    v = isArr ? [] : {};
    globalThis.__rt._set_prop(u, key, v);
  }
  return v;
};

globalThis.__rt.tail_ref = (p) => {
  const slot = p.$p;
  if (slot === null || typeof slot !== "object" || slot.$s !== undefined) {
    return { $p: slot, $m: p.$m };
  }
  let record = slot.$b[slot.$o];
  if (record === undefined) {
    record = {};
    slot.$b[slot.$o] = record;
  }
  if (globalThis.__rt._boxes !== null && record !== null && typeof record === "object") {
    globalThis.__rt._boxes.set(record, slot);
  }
  return { $p: record, $m: p.$m };
};
globalThis.__rt.tail_raw = (p) => ({
  $p:
    p.$p !== null &&
    typeof p.$p === "object" &&
    !(p.$p.$b !== undefined && p.$p.$o !== undefined)
      ? globalThis.__rt.box(p.$p)
      : p.$p,
  $m: p.$m,
});

// A sized-to-unsized coercion leaves the tail in a record field. An allocated
// unsized struct keeps it after the header. Both return the original storage.
globalThis.__rt.tail_slice = (record, key, len, bo, es) => {
  if (record === null || typeof record !== "object") {
    return globalThis.__rt.slice_from_parts(record, len);
  }
  if (record.$b !== undefined && record.$o !== undefined && record.$s !== undefined) {
    const shifted =
      bo !== undefined && bo > 0
        ? { $b: record.$b, $o: record.$o + bo, $s: record.$s }
        : record;
    return globalThis.__rt.slice_from_parts(shifted, len);
  }
  const slot = globalThis.__rt._boxes.get(record);
  let sbuf = slot === undefined ? undefined : slot.$b;
  while (sbuf !== null && sbuf !== undefined && typeof sbuf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(sbuf);
      if (u !== sbuf) {
        sbuf = u;
        continue;
      }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(sbuf);
      if (pv !== undefined) {
        sbuf = pv.buf;
        continue;
      }
    }
    break;
  }
  const block = sbuf === undefined || sbuf === null ? undefined : globalThis.__rt._heap_block(sbuf);
  if (block !== undefined && block.hdr !== undefined) {
    const active = block.typed !== undefined ? block.typed : sbuf;
    return { $b: active, $o: slot.$o + block.hdr, $l: len };
  }
  const tail = record[key];
  if (tail === undefined && len === 0) {
    return { $b: globalThis.__rt._field_view(record, key, bo, true), $o: 0, $l: 0 };
  }
  if (tail !== null && typeof tail === "object" && globalThis.__rt._boxes !== null) {
    const offBo = bo !== undefined ? bo : 0;
    const ps = block !== undefined ? block.es : (es !== undefined ? offBo + len * es : undefined);
    globalThis.__rt._track_field(
      record,
      key,
      offBo,
      ps,
      slot,
    );
  }
  return { $b: tail, $o: 0, $l: len };
};
globalThis.__rt.tail_slice_raw = (p, key, bo, es) => {
  const slot = p.$p;
  if (slot === null || typeof slot !== "object") {
    return globalThis.__rt.slice_from_parts(slot, p.$m);
  }
  if (slot.$s !== undefined) {
    const shifted =
      bo !== undefined && bo > 0
        ? { $b: slot.$b, $o: slot.$o + bo, $s: slot.$s }
        : slot;
    return globalThis.__rt.slice_from_parts(shifted, p.$m);
  }
  let sbuf = slot.$b;
  while (sbuf !== null && sbuf !== undefined && typeof sbuf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(sbuf);
      if (u !== sbuf) {
        sbuf = u;
        continue;
      }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(sbuf);
      if (pv !== undefined) {
        sbuf = pv.buf;
        continue;
      }
    }
    break;
  }
  const block = sbuf === undefined || sbuf === null ? undefined : globalThis.__rt._heap_block(sbuf);
  if (block !== undefined && block.hdr !== undefined) {
    const active = block.typed !== undefined ? block.typed : sbuf;
    return { $b: active, $o: slot.$o + block.hdr, $l: p.$m };
  }
  const rec = slot.$b[slot.$o];
  const tail = rec !== null && typeof rec === "object" ? rec[key] : rec;
  if (tail === undefined && p.$m === 0) {
    if (block !== undefined) {
      const off = bo !== undefined ? bo : block.es;
      const sc = globalThis.__rt.scale(slot, block.es);
      return typeof sc === "number"
        ? { $b: (sc + off) >>> 0, $o: 0, $l: 0 }
        : { $b: sc.$b, $o: sc.$o + off, $s: sc.$s, $l: 0 };
    }
    if (rec !== null && typeof rec === "object") {
      return { $b: globalThis.__rt._field_view(rec, key, bo, true), $o: 0, $l: 0 };
    }
    return globalThis.__rt.slice_from_parts(slot, 0);
  }
  if (
    tail !== null &&
    typeof tail === "object" &&
    globalThis.__rt._boxes !== null &&
    bo !== undefined
  ) {
    const ps = block !== undefined ? block.es : (es !== undefined ? bo + p.$m * es : undefined);
    globalThis.__rt._track_field(
      rec,
      key,
      bo,
      ps,
      slot,
    );
  }
  return { $b: tail, $o: 0, $l: p.$m };
};

// _register(buf, bytes, zeroed, es, sk, ind1, cl): a new block, and the pointer to its start.
// Always initializes every metadata property unconditionally in one fixed order so all block
// records share a single monomorphic hidden class even after `_retype`/`realloc` mutations.
globalThis.__rt._register = (buf, bytes, zeroed, es, sk, ind1, cl, align) => {
  const hasEs = es !== undefined;
  buf[_blk] = {
    bytes: bytes,
    es: hasEs ? es : 1,
    fresh: !hasEs,
    zeroed: zeroed,
    sk: sk,
    ind1: !!ind1,
    nb1: 0,
    cl: cl,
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
    align: align > 16 ? align : 16,
  };
  return { $b: buf, $o: 0 };
};

// alloc(size, align): `__rust_alloc`. Returns a plain byte-granular array;
// `_retype` allocates a distinct typed array on first wider cast so pre-retype
// `*mut u8` and post-retype `*mut T` pointers stay unambiguous with zero Proxy.
//
// A zero sized allocation never reaches here: `Layout` of a ZST is handled in
// `alloc` itself, which hands back a dangling pointer.
globalThis.__rt.alloc = (size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.all_raw) {
    return globalThis.__rt._w2.alloc(size, align);
  }
  if (size > 0x2000000 || !Number.isFinite(size)) return 0;
  let buf;
  try {
    buf = globalThis.__rt._mk_arr(size);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, size, false, undefined, undefined, undefined, undefined, align);
};

// alloc_zeroed(size, align): `__rust_alloc_zeroed`. Allocates an OS-zeroed
// `Uint8Array(size)` (O(1) zeroing, 1 byte/elem, avoiding V8's 2^27 JSArray cap
// and double-zeroing); `_retype` creates a zero-copy TypedArray over the same
// `ArrayBuffer` for POD scalar buffers >= 64 bytes or materializes a JS Array
// for non-TypedArray types (`bool`, structs, refs).
globalThis.__rt.alloc_zeroed = (size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.all_raw) {
    return globalThis.__rt._w2.alloc_zeroed(size, align);
  }
  let buf;
  try {
    buf = new Uint8Array(size);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, size, true, undefined, undefined, undefined, undefined, align);
};

// alloc_raw_u8(size, align) / alloc_raw_u8_zeroed(size, align): `__rust_alloc`
// and `__rust_alloc_zeroed` for raw allocations proven to hold only numeric
// scalar/byte data (never JS objects, bools, or World-1 pointers). Backing with
// a byte-granular `Uint8Array` lets `_scalar_view` construct zero-copy native
// TypedArray views instead of `_arr_scalar_proxy` Proxies and enables native
// `Uint8Array.set()` / `fill()`.
globalThis.__rt.alloc_raw_u8 = (size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.all_raw) {
    return globalThis.__rt._w2.alloc(size, align);
  }
  let buf;
  try {
    buf = new Uint8Array(size);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, size, false, 1, "u8", undefined, undefined, align);
};

globalThis.__rt.alloc_raw_u8_zeroed = (size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.all_raw) {
    return globalThis.__rt._w2.alloc_zeroed(size, align);
  }
  let buf;
  try {
    buf = new Uint8Array(size);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, size, false, 1, "u8", undefined, undefined, align);
};

// dealloc(ptr, size, align): `__rust_dealloc`. The block is unregistered and
// poisoned: emptying the array makes every stale pointer into it read
// `undefined` rather than the value it used to hold, and the `_freed` mark turns
// a later cast through that pointer into a refusal that says so. Its synthetic
// address, if it was ever asked for, goes back to the free list (`addr`).
globalThis.__rt.dealloc = (p, size, align) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      globalThis.__rt._w2.dealloc(w2Addr, size, align);
      return;
    }
  }
  let buf = null;
  let block;
  if (
    p !== null && typeof p === "object" &&
    p.$pr === undefined && p.$pv === undefined &&
    (buf = p.$b) != null &&
    (!_has_views || buf[globalThis.__rt._view_sym] === undefined)
  ) {
    block = globalThis.__rt._blk_get(buf);
  }
  if (block === undefined) {
    buf = _dealloc_unwrap(p);
    block = buf === null ? undefined : globalThis.__rt._blk_get(buf);
    if (block === undefined) {
      throw __rt.abort_error(new Error("mires: this pointer does not name a live heap block, so it cannot be deallocated"));
    }
  }
  const active = block.typed !== undefined ? block.typed : buf;
  buf[_blk] = undefined;
  if (block.raw !== undefined) {
    block.raw[_blk] = undefined;
    if (Array.isArray(block.raw)) block.raw.length = 0;
    else _has_freed_ta = true;
    block.raw[globalThis.__rt._freed] = true;
  }
  if (globalThis.__rt._split_of !== null && block.split !== undefined) {
    block.split.buf.length = 0;
    block.split.buf[globalThis.__rt._freed] = true;
    if (_has_minted_addrs && globalThis.__rt._addrs.has(block.split.buf)) globalThis.__rt._addr_release(block.split.buf);
  }
  if (globalThis.__rt._region_of !== null && block.regions !== undefined) {
    globalThis.__rt._region_dealloc(block, active);
  }
  block.sv = undefined;
  block.svk = undefined;
  block.sv2 = undefined;
  block.svk2 = undefined;
  block.svp = undefined;
  if (block.typed !== undefined) block.typed[_blk] = undefined;
  if (_has_minted_addrs && globalThis.__rt._addrs.has(active)) globalThis.__rt._addr_release(active);
  if (globalThis.__rt._flatten_view_of !== null && Array.isArray(active) && active.length === 1) {
    globalThis.__rt._flatten_dealloc(active);
  }
  if (Array.isArray(active)) active.length = 0;
  else _has_freed_ta = true;
  active[globalThis.__rt._freed] = true;
};
globalThis.__rt._flatten_dealloc = (active) => {
  const inner = active[0];
  if (inner !== null && typeof inner === "object") {
    const fv = globalThis.__rt._flatten_view_of.get(inner);
    if (fv !== undefined && fv.buf === active) {
      if (Array.isArray(inner)) inner.length = 0;
      else _has_freed_ta = true;
      inner[globalThis.__rt._freed] = true;
      if (_has_minted_addrs && globalThis.__rt._addrs.has(inner)) globalThis.__rt._addr_release(inner);
    }
  }
};
function _dealloc_unwrap(p) {
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p);
  }
  while (p !== null && typeof p === "object" && (p.$pr !== undefined || p.$pv !== undefined)) {
    p = p.$pv !== undefined ? p.$pv : p.$pr;
  }
  let buf = p === null || typeof p !== "object" ? null : p.$b;
  while (buf != null && typeof buf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(buf);
      if (u !== buf) { buf = u; continue; }
    }
    if (globalThis.__rt._chunk_view_of !== null) {
      const cv = globalThis.__rt._chunk_view_of.get(buf);
      if (cv !== undefined) { buf = cv.buf; continue; }
    }
    if (globalThis.__rt._pod_elem_view_of !== null) {
      const pev = globalThis.__rt._pod_elem_view_of.get(buf);
      if (pev !== undefined) { buf = pev.buf; continue; }
    }
    if (globalThis.__rt._pod_unelem_of !== null) {
      const pub = globalThis.__rt._pod_unelem_of.get(buf);
      if (pub !== undefined) { buf = pub.buf; continue; }
    }
    if (globalThis.__rt._pod_unbyte_of !== null) {
      const ub = globalThis.__rt._pod_unbyte_of.get(buf);
      if (ub !== undefined) { buf = ub.buf; continue; }
    }
    if (globalThis.__rt._flatten_view_of !== null) {
      const fv = globalThis.__rt._flatten_view_of.get(buf);
      if (fv !== undefined) { buf = fv.buf; continue; }
    }
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(buf);
      if (ev !== undefined) { buf = ev.buf; continue; }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(buf);
      if (pv !== undefined) { buf = pv.buf; continue; }
    }
    if (globalThis.__rt._sign_view_of !== null) {
      const sv = globalThis.__rt._sign_view_of.get(buf);
      if (sv !== undefined) { buf = sv; continue; }
    }
    if (globalThis.__rt._scalar_view_of !== null) {
      const sc = globalThis.__rt._scalar_view_of.get(buf);
      if (sc !== undefined) { buf = sc.buf; continue; }
    }
    if (globalThis.__rt._split_of !== null) {
      const sp = globalThis.__rt._split_of.get(buf);
      if (sp !== undefined) { buf = sp.raw; continue; }
    }
    if (globalThis.__rt._region_of !== null) {
      const reg = globalThis.__rt._region_of.get(buf);
      if (reg !== undefined) { buf = reg.addrBuf; continue; }
    }
    break;
  }
  return buf;
}

globalThis.__rt.realloc = (p, size, align, new_size) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      return globalThis.__rt._w2.realloc(w2Addr, size, align, new_size);
    }
  }
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p);
  }
  let wasScaled = p !== null && typeof p === "object" && (p.$s !== undefined || p.$pv !== undefined);
  while (p !== null && typeof p === "object" && (p.$pr !== undefined || p.$pv !== undefined)) {
    p = p.$pv !== undefined ? p.$pv : p.$pr;
  }
  let buf = p === null || typeof p !== "object" ? null : p.$b;
  while (buf != null && typeof buf === "object") {
    if (globalThis.__rt._bv !== null) {
      const u = globalThis.__rt._bv.unwrap_buf(buf);
      if (u !== buf) { buf = u; continue; }
    }
    if (globalThis.__rt._chunk_view_of !== null) {
      const cv = globalThis.__rt._chunk_view_of.get(buf);
      if (cv !== undefined) { buf = cv.buf; continue; }
    }
    if (globalThis.__rt._pod_elem_view_of !== null) {
      const pev = globalThis.__rt._pod_elem_view_of.get(buf);
      if (pev !== undefined) { wasScaled = true; buf = pev.buf; continue; }
    }
    if (globalThis.__rt._pod_unelem_of !== null) {
      const pub = globalThis.__rt._pod_unelem_of.get(buf);
      if (pub !== undefined) { buf = pub.buf; continue; }
    }
    if (globalThis.__rt._pod_unbyte_of !== null) {
      const ub = globalThis.__rt._pod_unbyte_of.get(buf);
      if (ub !== undefined) { buf = ub.buf; continue; }
    }
    if (globalThis.__rt._flatten_view_of !== null) {
      const fv = globalThis.__rt._flatten_view_of.get(buf);
      if (fv !== undefined) { wasScaled = true; buf = fv.buf; continue; }
    }
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(buf);
      if (ev !== undefined) { buf = ev.buf; continue; }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(buf);
      if (pv !== undefined) { buf = pv.buf; continue; }
    }
    if (globalThis.__rt._scalar_view_of !== null) {
      const sc = globalThis.__rt._scalar_view_of.get(buf);
      if (sc !== undefined) { buf = sc.buf; continue; }
    }
    break;
  }
  const block = buf === null ? undefined : globalThis.__rt._heap_block(buf);
  if (block === undefined) {
    throw __rt.abort_error(new Error("mires: this pointer does not name a live heap block, so it cannot be reallocated"));
  }
  const isTail = block.split !== undefined && block.split.tail === true;
  if (isTail) {
    const sp = block.split;
    if (new_size < sp.pad || (new_size - sp.pad) % sp.es !== 0) {
      throw __rt.abort_error(new Error("mires: a heap block of " + new_size + " bytes is not a whole number of " + sp.es + "-byte elements"));
    }
  } else if (new_size % block.es !== 0) {
    throw __rt.abort_error(new Error("mires: a heap block of " + new_size + " bytes is not a whole number of " + block.es + "-byte elements"));
  }
  const active = block.typed !== undefined ? block.typed : buf;
  if (ArrayBuffer.isView(active)) {
    const newLen = new_size / block.es;
    const oldRaw = block.raw;
    let nextRaw = oldRaw;
    let nextActive;
    try {
      if (oldRaw !== undefined && oldRaw instanceof Uint8Array && block.typed === active && active.buffer === oldRaw.buffer) {
        nextRaw = new Uint8Array(new_size);
        nextActive = new active.constructor(nextRaw.buffer, 0, newLen);
      } else {
        nextActive = new active.constructor(newLen);
      }
    } catch (e) {
      if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
      throw globalThis.__rt.abort_error(e);
    }
    nextActive.set(active.length <= newLen ? active : active.subarray(0, newLen));
    active[_blk] = undefined;
    nextActive[_blk] = block;
    if (nextRaw !== oldRaw) {
      oldRaw[_blk] = undefined;
      oldRaw[globalThis.__rt._freed] = true;
      nextRaw[_blk] = block;
      block.raw = nextRaw;
    }
    if (block.typed === active) block.typed = nextActive;
    block.bytes = new_size;
    block.sv = undefined;
    block.svk = undefined;
    block.sv2 = undefined;
    block.svk2 = undefined;
    block.svp = undefined;
    if (_has_minted_addrs && globalThis.__rt._addrs.has(active)) globalThis.__rt._addr_release(active);
    active[globalThis.__rt._freed] = true;
    _has_freed_ta = true;
    if (wasScaled || p.$s !== undefined) {
      if (globalThis.__rt._bv === null && p.$o === 0) return { $b: nextActive, $o: 0 };
      let raw = block.raw;
      if (raw === undefined) {
        raw = [];
        block.raw = raw;
        block.typed = nextActive;
        _has_typed_blocks = true;
        raw[_blk] = block;
      }
      return { $b: raw, $o: p.$o };
    }
    if (oldRaw !== undefined && p.$b === oldRaw) return { $b: nextRaw, $o: p.$o };
    return { $b: nextActive, $o: p.$o };
  }
  if (isTail) {
    const sp = block.split;
    const newCount = Math.floor((new_size - sp.pad) / sp.es);
    const nextActiveLen = Math.max(1, Math.floor(new_size / block.es));
    if (newCount > 0x2000000 || nextActiveLen > 0x2000000) return 0;
    block.bytes = new_size;
    if (newCount <= sp.buf.length) sp.buf.length = newCount;
    else for (let i = sp.buf.length; i < newCount; i++) sp.buf.push(undefined);
    sp.end = sp.pad + newCount * sp.es;
    if (nextActiveLen <= active.length) active.length = nextActiveLen;
    else for (let i = active.length; i < nextActiveLen; i++) active.push(undefined);
  } else {
    const nextLen = new_size / block.es;
    if (nextLen > 0x2000000) return 0;
    block.bytes = new_size;
    if (nextLen <= active.length) active.length = nextLen;
    else for (let i = active.length; i < nextLen; i++) active.push(undefined);
  }
  if (_has_minted_addrs && globalThis.__rt._addrs.has(active)) globalThis.__rt._addr_release(active, new_size);
  if (wasScaled || p.$s !== undefined) {
    if (globalThis.__rt._bv === null && p.$o === 0) return { $b: active, $o: 0 };
    let raw = block.raw;
    if (raw === undefined) {
      raw = [];
      block.raw = raw;
      block.typed = active;
      _has_typed_blocks = true;
      raw[_blk] = block;
    }
    return { $b: raw, $o: p.$o };
  }
  return { $b: p.$b, $o: p.$o };
};

// unscale_1_ind(p, mk, rd, wr): casts a byte pointer `*mut u8` to a pointer to
// a 1-byte indirect struct `*mut T` (e.g. `Dummy { _data: u8 }`, `Foo(u8)`).
// Fresh heap allocations (from `Global.allocate` / `alloc_zeroed`) keep or
// materialize a real JS Array of live `T` objects so `&mut T` mutations
// (`Clone::clone_from`, `Drop::drop`, field stores) update elements in place
// instead of mutating detached temporary objects returned by a `pod_view` Proxy.
// Existing byte buffers (`&[u8]`, initialized `Vec<u8>`) fall back to `pod_view`.
globalThis.__rt.unscale_1_ind = (p, mk, rd, wr, tag) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      const live = { $b: globalThis.__rt._w2.live_bytes(), $o: w2Addr & 0x7fffffff };
      if (p !== null && typeof p === "object" && p.$l !== undefined) live.$l = p.$l;
      p = live;
    }
  }
  if (typeof p === "number") {
    return p > 0 && p < 4096 ? globalThis.__rt._dangling(p) : p;
  }
  if (p !== null && typeof p === "object") {
    const wrap = (b, o) => (p.$l !== undefined ? { $b: b, $o: o, $l: p.$l } : { $b: b, $o: o });
    if (p.$b !== null && typeof p.$b === "object" && globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(p.$b);
      if (pv !== undefined) {
        if (tag === 1 && pv.tag === "b2u") {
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
            return wrap(pv.buf, p.$o);
          }
        }
        const pb = globalThis.__rt._blk_get(pv.buf);
        if (pb !== undefined && (tag === undefined ? pb.ind1 : pb.nb1 === tag)) {
          return wrap(pv.buf, p.$o);
        }
      }
    }
    if (globalThis.__rt._blocks !== null) {
      const rawBuf = globalThis.__rt._bv !== null && p.$b !== null && typeof p.$b === "object"
        ? globalThis.__rt._bv.unwrap_buf(p.$b)
        : p.$b;
      const block = rawBuf !== null && typeof rawBuf === "object"
        ? globalThis.__rt._heap_block(rawBuf)
        : undefined;
      if (tag === undefined && globalThis.__rt._rg !== null && block !== undefined && !block.fresh && typeof p.$o === "number" && (block.regions !== undefined || block.es > 1)) {
        const byteOff = (block.typed !== undefined && rawBuf !== block.typed) || p.$s !== undefined || rawBuf !== p.$b
          ? p.$o
          : p.$o * block.es;
        const regSlot = globalThis.__rt._region_get_or_create(block, rawBuf, byteOff, 1, undefined, undefined, true);
        if (regSlot !== undefined) return p.$l !== undefined ? { $b: regSlot.$b, $o: regSlot.$o, $l: p.$l } : regSlot;
      }
      if (block !== undefined && block.es === 1 && (tag === undefined || typeof wr !== "function")) {
        if (globalThis.__rt._fresh_blks !== null && block.fresh) {
          if (block.zeroed) {
            const res = globalThis.__rt._retype(p, block, 1, mk);
            if (tag === undefined) block.ind1 = true;
            else block.nb1 = tag;
            return p.$l !== undefined && res !== null && typeof res === "object" && res.$l === undefined
              ? { $b: res.$b, $o: res.$o, $l: p.$l }
              : res;
          }
          let hasByte = ArrayBuffer.isView(rawBuf) ||
            (typeof p.$o === "number" && typeof rawBuf[p.$o] === "number");
          if (!hasByte && rawBuf !== null && typeof rawBuf === "object") {
            if (Array.isArray(rawBuf)) {
              for (let i = 0; i < rawBuf.length; i++) {
                if (typeof rawBuf[i] === "number") {
                  hasByte = true;
                  break;
                }
              }
            } else {
              const keys = Object.keys(rawBuf);
              for (let i = 0; i < keys.length; i++) {
                if (typeof rawBuf[keys[i]] === "number") {
                  hasByte = true;
                  break;
                }
              }
            }
          }
          if (!hasByte) {
            block.fresh = false;
            if (tag === undefined) block.ind1 = true;
            else block.nb1 = tag;
            return rawBuf === p.$b ? p : wrap(rawBuf, p.$o);
          }
        } else if (tag === undefined ? block.ind1 : block.nb1 === tag) {
          const active = block.typed !== undefined ? block.typed : rawBuf;
          return active === p.$b ? p : wrap(active, p.$o);
        } else if (tag === undefined && block.split !== undefined && block.split.es === 1 && typeof p.$o === "number" && p.$o >= block.split.pad && p.$o <= block.split.end) {
          return wrap(block.split.buf, p.$o - block.split.pad);
        } else if (tag === undefined && block.split === undefined && typeof p.$o === "number" && p.$o >= 1) {
          const sp = globalThis.__rt._split_init(rawBuf, block, p.$o, 1, undefined, 0);
          if (sp !== undefined) return wrap(sp.buf, p.$o - sp.pad);
        }
      }
    }
  }
  if (tag !== undefined) {
    return globalThis.__rt.pod_view(p, rd, wr, true, tag === 1 ? "u2b" : undefined, tag === 1 ? "b2u" : undefined);
  }
  return globalThis.__rt.pod_view(p, rd, wr);
};

// alloc_error(size, align): `__rust_alloc_error_handler`. Diverging, and there
// is nothing better to do: a JavaScript array does not run out before the
// engine does.
globalThis.__rt.alloc_error = (size, align) => {
  throw __rt.abort_error(new Error(
    "mires: memory allocation of " + size + " bytes failed",
  ));
};

// ---------------------------------------------------------------------------
// Tier A typed managed heap (zero-WeakMap fast path for Global RawVec & Box)
// ---------------------------------------------------------------------------
globalThis.__rt.t_box_new_tracked = (x) => {
  const s = { $b: [x], $o: 0 };
  if (x !== null && typeof x === "object" && globalThis.__rt._boxes !== null) {
    globalThis.__rt._boxes.set(x, s);
  }
  return s;
};

globalThis.__rt.t_box_new_blk = (x, size, sk, ind1, cl) =>
  globalThis.__rt._register([x], size, false, size, sk, ind1, cl);

globalThis.__rt.t_box_new_blk_tracked = (x, size, ind1, cl) => {
  const s = globalThis.__rt._register([x], size, false, size, undefined, ind1, cl);
  if (x !== null && typeof x === "object" && globalThis.__rt._boxes !== null) {
    globalThis.__rt._boxes.set(x, s);
  }
  return s;
};

globalThis.__rt.t_alloc_ta_blk = (cap, k, sk) => {
  const Ctor = globalThis.__rt._tv_ctors[k];
  const es = Ctor.BYTES_PER_ELEMENT;
  if (cap === 0) return globalThis.__rt._dangling(es);
  let buf;
  try {
    buf = new Ctor(cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, cap * es, false, es, sk);
};

globalThis.__rt.t_alloc_arr_blk = (cap, es, align, sk, ind1, cl) => {
  if (cap === 0) return globalThis.__rt._dangling(align);
  if (cap > 0x2000000 || !Number.isFinite(cap)) return 0;
  let buf;
  try {
    buf = globalThis.__rt._mk_arr(cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  return globalThis.__rt._register(buf, cap * es, false, es, sk, ind1, cl);
};

globalThis.__rt.t_alloc_arr = (cap, mk, tracked) => {
  if (cap > 0x2000000 || !Number.isFinite(cap)) return 0;
  let buf;
  try {
    buf = globalThis.__rt._mk_arr(cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  if (cap === 1 && typeof mk === "function") {
    const shell = mk();
    if (shell !== null && typeof shell === "object") {
      buf[0] = shell;
      if (tracked && globalThis.__rt._boxes !== null) {
        globalThis.__rt._boxes.set(shell, { $b: buf, $o: 0 });
      }
    }
  }
  return { $b: buf, $o: 0 };
};

globalThis.__rt.t_alloc_z = (cap, zeroed, mk, tracked) => {
  if (zeroed) {
    if (typeof mk !== "function") {
      throw __rt.abort_error(new Error(
        "mires: a zeroed heap block cannot be initialized for this element type",
      ));
    }
    if (cap > 0x2000000 || !Number.isFinite(cap)) return 0;
    const buf = [];
    for (let i = 0; i < cap; i++) {
      const v = mk();
      buf.push(v);
      if (tracked && v !== null && typeof v === "object" && globalThis.__rt._boxes !== null) {
        globalThis.__rt._boxes.set(v, { $b: buf, $o: i });
      }
    }
    return { $b: buf, $o: 0 };
  }
  if (cap > 0x2000000 || !Number.isFinite(cap)) return 0;
  let buf;
  try {
    buf = globalThis.__rt._mk_arr(cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  if (cap === 1 && mk != null) {
    const shell = typeof mk === "function" ? mk() : (typeof mk.$u === "function" ? mk.$u() : undefined);
    if (shell !== null && typeof shell === "object") {
      buf[0] = shell;
      if (tracked && globalThis.__rt._boxes !== null) {
        globalThis.__rt._boxes.set(shell, { $b: buf, $o: 0 });
      }
    }
  }
  return { $b: buf, $o: 0 };
};

globalThis.__rt.t_realloc_ta = (p, old_cap, new_cap, k) => {
  const b = p.$b;
  let next;
  try {
    next = new globalThis.__rt._tv_ctors[k](new_cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  if (ArrayBuffer.isView(b)) {
    next.set(old_cap <= new_cap ? b : b.subarray(0, new_cap));
  } else {
    const n = old_cap < new_cap ? old_cap : new_cap;
    for (let i = 0; i < n; i++) next[i] = b[p.$o + i];
  }
  return { $b: next, $o: 0 };
};

globalThis.__rt.t_realloc_ta_checked = (p, old_cap, new_cap, k) => {
  const b = p.$b;
  if (globalThis.__rt._blocks !== null) {
    const block = globalThis.__rt._blk_get(b);
    if (block !== undefined) {
      const es = globalThis.__rt._tv_ctors[k].BYTES_PER_ELEMENT;
      return globalThis.__rt.realloc(p, old_cap * es, es, new_cap * es);
    }
  }
  let next;
  try {
    next = new globalThis.__rt._tv_ctors[k](new_cap);
  } catch (e) {
    if (e instanceof RangeError && !globalThis.__rt.is_abort(e)) return 0;
    throw globalThis.__rt.abort_error(e);
  }
  if (ArrayBuffer.isView(b)) {
    next.set(old_cap <= new_cap ? b : b.subarray(0, new_cap));
    return { $b: next, $o: 0 };
  }
  const n = old_cap < new_cap ? old_cap : new_cap;
  for (let i = 0; i < n; i++) next[i] = b[p.$o + i];
  return { $b: next, $o: 0 };
};

globalThis.__rt.t_realloc_arr = (p, new_cap) => {
  if (new_cap > 0x2000000) return 0;
  const b = p.$b;
  const old_len = b.length;
  if (new_cap <= old_len) {
    b.length = new_cap;
  } else {
    for (let i = old_len; i < new_cap; i++) b.push(undefined);
    if (globalThis.__rt._addr_on_grow !== null) globalThis.__rt._addr_on_grow(b, -1);
  }
  return { $b: b, $o: 0 };
};

globalThis.__rt.t_realloc_arr_checked = (p, old_cap, new_cap, es) => {
  const b = p.$b;
  if (globalThis.__rt._blocks !== null && globalThis.__rt._blk_get(b) !== undefined) {
    return globalThis.__rt.realloc(p, old_cap * es, 1, new_cap * es);
  }
  if (new_cap > 0x2000000) return 0;
  const old_len = b.length;
  if (new_cap <= old_len) {
    b.length = new_cap;
  } else {
    for (let i = old_len; i < new_cap; i++) b.push(undefined);
    if (globalThis.__rt._addr_on_grow !== null) globalThis.__rt._addr_on_grow(b, -1);
  }
  return { $b: b, $o: 0 };
};

globalThis.__rt.t_dealloc_maybe = (p) => {
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
    const w2Addr = globalThis.__rt._w2.recover_addr(p);
    if (w2Addr !== 0) {
      globalThis.__rt._w2.dealloc(w2Addr, 0, 1);
      return;
    }
  }
  if (globalThis.__rt._blocks !== null) {
    if (p !== null && typeof p === "object" && p.$pr === undefined && p.$pv === undefined) {
      const b = p.$b;
      if (b != null && (!_has_views || b[globalThis.__rt._view_sym] === undefined)) {
        if (globalThis.__rt._blk_get(b) !== undefined) globalThis.__rt.dealloc(p, 0, 1);
        return;
      }
    }
    _t_dealloc_maybe_slow(p);
  }
};
function _t_dealloc_maybe_slow(p) {
  if (globalThis.__rt._blocks !== null) {
    const buf = _dealloc_unwrap(p);
    if (buf != null && globalThis.__rt._blk_get(buf) !== undefined) {
      globalThis.__rt.dealloc({ $b: buf, $o: 0 }, 0, 1);
    }
  }
}

// rc_str_from_raw(p): recovers `{ $p, $m }` pointing at `RcInner<str>` or
// `ArcInner<str>` from a fat `*const str` / `*mut str` slice pointer (after
// `Rc::from_raw` / `Weak::from_raw` has already applied `byte_sub(offset)`).
globalThis.__rt.rc_str_from_raw = (p) => {
  if (p !== null && typeof p === "object" && p.$b !== undefined) {
    if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active) {
      const w2Addr = globalThis.__rt._w2.recover_addr(p);
      if (w2Addr !== 0) {
        return { $p: w2Addr, $m: p.$l };
      }
    }
    let buf = p.$b;
    while (buf !== null && buf !== undefined && typeof buf === "object") {
      if (globalThis.__rt._bv !== null) {
        const u = globalThis.__rt._bv.unwrap_buf(buf);
        if (u !== buf) {
          buf = u;
          continue;
        }
      }
      if (globalThis.__rt._pod_view_of !== null) {
        const pv = globalThis.__rt._pod_view_of.get(buf);
        if (pv !== undefined) {
          buf = pv.buf;
          continue;
        }
      }
      break;
    }
    if (buf !== null && typeof buf === "object") {
      if (globalThis.__rt._blocks !== null) {
        const blk = globalThis.__rt._heap_block(buf);
        if (blk !== undefined && blk.hdr !== undefined) {
          const active = blk.typed !== undefined ? blk.typed : buf;
          return { $p: { $b: active, $o: 0 }, $m: p.$l };
        }
      }
      if (p.$l === 0 && globalThis.__rt._dangling_of.has(buf)) {
        return { $p: { $b: buf, $o: 0 }, $m: 0 };
      }
    }
    if (typeof buf === "number") {
      return { $p: buf, $m: p.$l };
    }
  }
  throw globalThis.__rt.abort_error(new Error(
    "mires: `Rc::<str>::from_raw` / `Arc::<str>::from_raw` pointer does not name a live RcInner<str> block",
  ));
};

// rc_str_to_raw(p): casts a fat `*const RcInner<str>` / `*mut RcInner<str>`
// pointer (including dangling `Weak::<str>::new()` sentinels) to a fat
// `*const str` slice `{ $b, $o, $l }`.
globalThis.__rt.rc_str_to_raw = (p) => {
  if (p !== null && typeof p === "object" && p.$p !== undefined) {
    const inner = p.$p;
    if (typeof inner === "number") {
      if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && (inner | 0) < 0) {
        return globalThis.__rt._w2.slice(inner, p.$m);
      }
      return { $b: inner, $o: 0, $l: p.$m };
    }
    if (inner !== null && typeof inner === "object" && inner.$b !== undefined) {
      if (globalThis.__rt._blocks !== null) {
        const blk = globalThis.__rt._blk_get(inner.$b);
        if (blk !== undefined && blk.hdr !== undefined) {
          const active = blk.typed !== undefined ? blk.typed : inner.$b;
          return { $b: active, $o: 1, $l: p.$m };
        }
      }
      return { $b: inner.$b, $o: inner.$o, $l: p.$m };
    }
  }
  throw globalThis.__rt.abort_error(new Error(
    "mires: cannot cast `RcInner<str>` / `ArcInner<str>` pointer to `*const str`",
  ));
};

// Module-local WeakMap and frozen dead-cell singleton for GC-native Rc/Arc/Weak
// raw-pointer recovery and dangling Weak::new() constants without mutating globalThis.
let _rc_raw_map = null;
globalThis.__rt.rc_raw_map = () => _rc_raw_map || (_rc_raw_map = new WeakMap());
globalThis.__rt.rc_raw_get = (p, mode) => {
  if (typeof p === "number" && globalThis.__rt._live_addrs !== null && p >= 4096) {
    p = globalThis.__rt.resolve_addr(p);
  }
  if (p === null || p === undefined || typeof p !== "object") return undefined;
  const H = Object.prototype.hasOwnProperty;
  if (mode === 0) {
    const b = H.call(p, "$b") ? p.$b : undefined;
    if (b === null || b === undefined || typeof b !== "object") return undefined;
    if (H.call(b, "$rc")) return b;
    if (globalThis.__rt._field_view_of !== null) {
      const fv = globalThis.__rt._field_view_of.get(b);
      if (fv !== undefined && fv.obj !== null && typeof fv.obj === "object" && H.call(fv.obj, "$rc")) {
        return fv.obj;
      }
    }
    return b;
  }
  if (mode === 1) {
    if (H.call(p, "$rc")) return p;
    if (H.call(p, "$b") && H.call(p, "$o") && p.$b !== null && typeof p.$b === "object") {
      const u = p.$b[p.$o];
      if (u !== null && u !== undefined && typeof u === "object" && H.call(u, "$rc")) return u;
    }
    return undefined;
  }
  const map = globalThis.__rt.rc_raw_map();
  if (mode === 2) {
    if (H.call(p, "$b") && p.$b !== null && typeof p.$b === "object" && H.call(p.$b, "$rc")) {
      return p.$b;
    }
    let c = map.get(p);
    if (c !== undefined) return c;
    if (H.call(p, "$b") && H.call(p, "$o") && p.$b !== null && typeof p.$b === "object") {
      const u = p.$b[p.$o];
      if (u !== null && u !== undefined && typeof u === "object") {
        c = map.get(u);
        if (c !== undefined) return c;
      }
    }
    return undefined;
  }
  let c = map.get(p);
  if (c !== undefined) return c;
  if (globalThis.__rt._sign_view_of !== null) {
    const sv = globalThis.__rt._sign_view_of.get(p);
    if (sv !== undefined) {
      c = map.get(sv);
      if (c !== undefined) return c;
    }
  }
  const blk = globalThis.__rt._blk_get(p);
  if (blk !== undefined && blk.raw !== undefined) {
    c = map.get(blk.raw);
    if (c !== undefined) return c;
  }
  if (globalThis.__rt._bv !== null) {
    const ub = globalThis.__rt._bv.unwrap_buf(p);
    if (ub !== p && ub !== null && typeof ub === "object") {
      c = map.get(ub);
      if (c !== undefined) return c;
      if (globalThis.__rt._sign_view_of !== null) {
        const sv = globalThis.__rt._sign_view_of.get(ub);
        if (sv !== undefined) {
          c = map.get(sv);
          if (c !== undefined) return c;
        }
      }
    }
  }
  return undefined;
};
let _rc_dead_cell = null;
globalThis.__rt.rc_dead_cell = () =>
  _rc_dead_cell || (_rc_dead_cell = Object.freeze({ $rc: 0, $wc: 0, $v: void 0 }));
globalThis.__rt.rc_bind = (c) => {
  const v = c.$v;
  if (v !== null && typeof v === "object" && globalThis.__rt._boxes !== null) {
    const s = c.$rp || (c.$rp = { $b: c, $o: "$v" });
    globalThis.__rt._boxes.set(v, s);
  }
  return c;
};
function _rc_clone_payload(v, sizedIndirect, cloner) {
  let fresh = v;
  if (sizedIndirect && typeof cloner === "function") {
    fresh = cloner(v);
  }
  if (fresh === v) {
    if (Array.isArray(v)) {
      if (!sizedIndirect && typeof cloner === "function") {
        const len = v.length;
        fresh = [];
        for (let i = 0; i < len; i++) fresh.push(cloner(v[i]));
      } else {
        fresh = v.slice();
      }
      if (!sizedIndirect) v.length = 0;
    } else if (ArrayBuffer.isView(v)) {
      fresh = v.slice();
    } else if (v instanceof Map) {
      fresh = new Map(v);
      v.clear();
    } else if (v instanceof Set) {
      fresh = new Set(v);
      v.clear();
    } else {
      const out = {};
      const keys = Object.keys(v);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        if (k === "__proto__") {
          Object.defineProperty(out, k, {
            value: v[k],
            writable: true,
            enumerable: true,
            configurable: true,
          });
        } else {
          out[k] = v[k];
        }
      }
      fresh = out;
    }
  } else if (!sizedIndirect && Array.isArray(v)) {
    v.length = 0;
  }
  return fresh;
}
globalThis.__rt.rc_detach_clone = (oldCell, sizedIndirect, cloner, bind) => {
  const v = oldCell.$v;
  let fresh = v;
  if (v !== null && typeof v === "object") {
    if (sizedIndirect) {
      if (oldCell.$rp === undefined) oldCell.$rp = { $b: oldCell, $o: "$v" };
    }
    if (oldCell.$tp === undefined) oldCell.$tp = v;
    fresh = _rc_clone_payload(v, sizedIndirect, cloner);
  }
  const nc = { $rc: 1, $wc: 1, $v: fresh };
  if (sizedIndirect && fresh !== null && typeof fresh === "object" && globalThis.__rt._boxes !== null) {
    const oldSlot = globalThis.__rt._boxes.peek(v);
    if (bind || (oldSlot !== undefined && oldSlot.$b === oldCell)) {
      const ns = (nc.$rp = { $b: nc, $o: "$v" });
      globalThis.__rt._boxes.set(fresh, ns);
    }
  }
  return nc;
};
globalThis.__rt.rc_try_take = (c, cloner) => {
  const v = c.$v;
  let out = v;
  if (v !== null && typeof v === "object") {
    if (c.$wc > 1) {
      if (c.$rp === undefined) c.$rp = { $b: c, $o: "$v" };
      if (c.$tp === undefined) c.$tp = v;
      out = _rc_clone_payload(v, true, cloner);
      if (out === v && Array.isArray(v)) out = v.slice();
    } else if (globalThis.__rt._boxes !== null) {
      globalThis.__rt._boxes.delete(v);
    }
  }
  c.$rc = 0;
  c.$v = undefined;
  c.$wc -= 1;
  return out;
};
globalThis.__rt.rc_tombstone = (c) => {
  const v = c.$v;
  if (v !== null && typeof v === "object") {
    if (c.$tp === undefined) c.$tp = v;
    if (Array.isArray(v)) v.length = 0;
  } else if (Array.isArray(c.$tp)) {
    c.$tp.length = 0;
  }
};


const _map_empty_slice = Object.freeze({ $b: Object.freeze([]), $o: 0, $l: 0 });

// mires::collections restricts keys through MapKey. Rust owns each Option<V>
// entry so it can move out the old value on replacement or removal. Snapshot
// the keys before iteration so later changes cannot mutate the returned slice.
globalThis.__rt.map_keys = (m) => {
  if (m.size === 0) return _map_empty_slice;
  const keys = Array.from(m.keys());
  return { $b: keys, $o: 0, $l: keys.length };
};

// map_values(m) -> `&[&Option<V>]`: a snapshot of the stored `Option<V>`
// entries in the same insertion order as `map_keys`, eliminating per-entry
// `Map.has`/`Map.get` lookups during `HashMap::iter`.
globalThis.__rt.map_values = (m) => {
  if (m.size === 0) return _map_empty_slice;
  const vals = Array.from(m.values());
  return { $b: vals, $o: 0, $l: vals.length };
};

// ---------------------------------------------------------------------------
// Async executor & Promise settlement
// ---------------------------------------------------------------------------

// settled(value, f): calls `f(x, ok)` when `value` settles.
//
// Tests `typeof v.then === "function"` (not `"then" in v`) so non-callable inherited
// `then` properties are treated as plain values. A non-thenable settles in a microtask
// rather than synchronously inside the caller's poll frame. Rejections deliver `ok === false`
// so Rust sees `Err(reason)` instead of an unhandled host rejection.
globalThis.__rt.settled = (value, f) => {
  const then = value !== null && value !== undefined ? value.then : undefined;
  if (typeof then === "function") {
    Reflect.apply(then, value, [
      (x) => f(x, true),
      (e) => f(e, false),
    ]);
    return;
  }
  queueMicrotask(() => f(value, true));
};

// The general host boundary used by mires-js. These helpers exist only where JavaScript syntax
// has no expression-level spelling the MIR backend can use directly.
globalThis.__rt.host_try = (f, drop) => {
  try {
    return { TAG: "Ok", _0: f() };
  } catch (error) {
    return { TAG: "Err", _0: error };
  } finally {
    if (drop !== undefined) drop();
  }
};

// Primitive conversion can call user code and throw even when the result is unused. Keep the
// catch boundary so bundlers do not erase or inline this call as a pure arithmetic expression.
globalThis.__rt.host_add = (left, right) => {
  try {
    return left + right;
  } catch (error) {
    throw error;
  }
};

globalThis.__rt.host_is_error = (value) => value instanceof Error;

globalThis.__rt.host_bad_read = (val, expected) => {
  let actual = val === null ? "null" : typeof val;
  if (val !== null && typeof val === "object") {
    try {
      const c = val.constructor;
      if (c && typeof c.name === "string" && c.name) actual = c.name;
    } catch (_) {}
  }
  throw new TypeError(
    expected !== undefined
      ? "host value does not match expected " + expected + " (got " + actual + ")"
      : "host value does not match its Rust representation (got " + actual + ")"
  );
};

globalThis.__rt.host_local_waker = (f) => ({
  data: f,
  vtable: ((target) => {
    const current = target.vtable;
    return current === null || current === undefined
      ? (target.vtable = {
          clone: globalThis.__rt.host_local_waker,
          wake: (callback) => callback(),
          wake_by_ref: (callback) => callback(),
          drop: () => {},
        })
      : current;
  })(globalThis.__rt.host_local_waker),
});

// Drives one concrete Rust Future directly via monomorphic `poll` and `drop` callbacks.
globalThis.__rt.host_spawn = (future, poll, drop) => {
  const state = { future, scheduled: false, polling: false, done: false };
  const finish = () => {
    if (state.done) return;
    state.done = true;
    try {
      if (drop !== undefined) drop(state);
    } finally {
      state.future = undefined;
    }
  };
  const schedule = () => {
    if (state.done || state.scheduled) return;
    state.scheduled = true;
    queueMicrotask(step);
  };
  const waker = globalThis.__rt.host_local_waker(schedule);
  const step = () => {
    if (state.done || state.polling) return;
    state.scheduled = false;
    state.polling = true;
    const ukey = Symbol.for("mires.unwind-state.v1");
    const ust0 = globalThis[ukey];
    const savedUnwind = ust0 ? ust0.d : 0;
    try {
      if (poll(state, waker)) finish();
    } catch (error) {
      const ust = globalThis[ukey];
      if (ust) ust.d = savedUnwind;
      if (globalThis.__rt.is_abort(error)) {
        state.done = true;
        state.future = undefined;
        throw error;
      }
      // A thrown poll is terminal too. Release the pinned future before propagating the host
      // error. `finish` is idempotent, so a throwing drop reached from the ready path is not run
      // twice here.
      finish();
      throw error;
    } finally {
      const ust = globalThis[ukey];
      if (ust) ust.d = savedUnwind;
      state.polling = false;
    }
  };
  step();
};

// The Promise terminal uses the same scheduler shape, but owns the resolver pair and settles only
// after the concrete future has been dropped. Promise resolution adopts returned thenables.
globalThis.__rt.host_future_promise = (future, poll, drop) =>
  new Promise((resolve, reject) => {
    const state = { future, scheduled: false, polling: false, done: false };
    const finish = () => {
      if (state.done) return;
      state.done = true;
      try {
        if (drop !== undefined) drop(state);
      } finally {
        state.future = undefined;
      }
    };
    const schedule = () => {
      if (state.done || state.scheduled) return;
      state.scheduled = true;
      queueMicrotask(step);
    };
    const waker = globalThis.__rt.host_local_waker(schedule);
    const step = () => {
      if (state.done || state.polling) return;
      state.scheduled = false;
      state.polling = true;
      const ukey = Symbol.for("mires.unwind-state.v1");
      const ust0 = globalThis[ukey];
      const savedUnwind = ust0 ? ust0.d : 0;
      try {
        const settled = poll(state, waker);
        if (settled.TAG !== "Ready") return;
        const result = settled._0;
        finish();
        (result.TAG === "Ok" ? resolve : reject)(result._0);
      } catch (error) {
        const ust = globalThis[ukey];
        if (ust) ust.d = savedUnwind;
        if (globalThis.__rt.is_abort(error)) {
          state.done = true;
          state.future = undefined;
          reject(error);
          return;
        }
        // Promise executors turn throws into rejections, but first release the Rust future. This
        // keeps captured values from leaking and preserves drop-before-settle ordering.
        try {
          finish();
        } catch (dropError) {
          const ust2 = globalThis[ukey];
          if (ust2) ust2.d = savedUnwind;
          reject(dropError);
          return;
        }
        reject(error);
      } finally {
        const ust = globalThis[ukey];
        if (ust) ust.d = savedUnwind;
        state.polling = false;
      }
    };
    step();
  });

globalThis.__rt.host_task = (f) => {
  const channel = new MessageChannel();
  channel.port1.onmessage = () => {
    channel.port1.close();
    channel.port2.close();
    f();
  };
  channel.port2.postMessage(undefined);
};

// The `%TypedArray%.prototype` accessors, captured when the runtime loads. They
// read a typed array's internal slots, so an own `length` or `subarray`
// property a host defines on one instance is never consulted, and the tag is
// `undefined` (never an exception, never a trap) for anything that is not a
// typed array, a Proxy included.
globalThis.__rt._typed_array = ((prototype) => ({
  length: Object.getOwnPropertyDescriptor(prototype, "length").get,
  tag: Object.getOwnPropertyDescriptor(prototype, Symbol.toStringTag).get,
  subarray: prototype.subarray,
}))(Object.getPrototypeOf(Uint8Array.prototype));

// u8array_from_bytes(s): a Rust byte slice `{ buf, off, len }` copied into a
// fresh exact-length `Uint8Array` (mires `JsUint8Array::from_slice`). One
// host operation per conversion: the loop is here, not one boundary call per
// byte in the program. The result never aliases Rust storage. A store into a
// `Uint8Array` wraps, so an `i8` element is read as its byte, and typed
// backing storage is copied with one `set`. A zero length slice reads nothing;
// its buffer may be a frozen dangling array or absent.
//
// The operation raises nothing but a registered abort, which is what lets the
// compiler classify it as non-throwing (`HostOperation::may_throw`). The record
// is checked before anything is read through it -- an integer length and
// offset, a plain array or typed array buffer that holds the range -- and
// whatever else goes wrong (an allocation the engine refuses, storage that is
// not bytes) becomes the same abort.
globalThis.__rt.u8array_from_bytes = (s) => {
  try {
    const len = s.$l;
    if (Number.isInteger(len) && len >= 0) {
      const out = new Uint8Array(len);
      if (len === 0) return out;
      const buf = s.$b;
      const off = s.$o;
      if (Number.isInteger(off) && off >= 0) {
        if (Array.isArray(buf)) {
          if (off + len <= buf.length) {
            for (let i = 0; i < len; i += 1) out[i] = buf[off + i];
            return out;
          }
        } else if (ArrayBuffer.isView(buf)) {
          const typed = globalThis.__rt._typed_array;
          if (off + len <= Reflect.apply(typed.length, buf, [])) {
            out.set(Reflect.apply(typed.subarray, buf, [off, off + len]));
            return out;
          }
        }
      }
    }
  } catch (error) {
    // Reported below, without reading the value that was thrown.
  }
  throw __rt.abort_error(new Error(
    "mires: this value is not a Rust byte slice, so it cannot be copied into a Uint8Array",
  ));
};

// u8array_length(view): the length of a `Uint8Array` from its internal slots
// (mires `JsUint8Array::len`), so an own `length` property cannot shadow
// it. A detached view has length zero. No host code runs: anything that is not
// a `Uint8Array` -- a Proxy, another typed array, a host value a declaration
// mistyped -- is refused with the same `TypeError` a mismatched host read
// raises (`mires.host.badread`), so cleanup still runs on the way out.
globalThis.__rt.u8array_length = (view) => {
  const typed = globalThis.__rt._typed_array;
  if (Reflect.apply(typed.tag, view, []) !== "Uint8Array") {
    throw new TypeError("host value does not match its Rust representation");
  }
  return Reflect.apply(typed.length, view, []);
};

// u8array_into_bytes(src, dst): a `Uint8Array`'s bytes written into the Rust
// byte slice `dst` (mires `JsUint8Array::copy_to_slice` and `to_vec`, which
// size `dst` from `u8array_length`). The lengths are checked again here, from
// the internal slots, so the helper is fail-closed on its own: a mismatch
// aborts before anything is written. The writes are the element stores Rust
// itself would make, so the storage keeps its element type, and nothing
// aliases `src` afterwards.
globalThis.__rt.u8array_into_bytes = (src, dst) => {
  const len = dst.$l;
  if (globalThis.__rt.u8array_length(src) !== len) {
    throw __rt.abort_error(new Error(
      "mires: a Uint8Array does not hold as many bytes as its Rust destination",
    ));
  }
  const buf = dst.$b;
  const off = dst.$o;
  if (ArrayBuffer.isView(buf)) {
    buf.set(src, off);
    return;
  }
  for (let i = 0; i < len; i += 1) buf[off + i] = src[i];
};

// Exact BigInt -> f32 conversion without intermediate f64 double-rounding when
// |x| > 2^53. Collapses bits below the top 53 bits of |x| into a single sticky
// LSB before scaling by the exact power of 2 and rounding once with Math.fround.
globalThis.__rt.i2f32_big = (x) => {
  const neg = x < BigInt("0");
  const n = neg ? -x : x;
  const bits = n.toString(2).length;
  if (bits <= 53) return Math.fround(Number(x));
  const shift = BigInt(bits - 53);
  const q = n >> shift;
  const sticky = (q << shift) !== n ? BigInt("1") : BigInt("0");
  const scaled = Number(q | sticky) * Math.pow(2, bits - 53);
  return Math.fround(neg ? -scaled : scaled);
};

// sync_boxes(buf, off, len): re-indexes `_boxes` entries for `buf[off..off+len]`
// after an indirect slice permutation, skipping all `_boxes` writes when none of
// the elements in the slice are tracked in `buf`.
globalThis.__rt.sync_boxes = (buf, off, len) => {
  const boxes = globalThis.__rt._boxes;
  if (boxes === null) return;
  let hasAny = false;
  let es;
  for (let i = 0; i < len; i++) {
    const val = buf[off + i];
    if (val !== null && typeof val === "object") {
      const prev = boxes.peek(val);
      if (prev !== undefined && prev.$b === buf && prev.$o >= off && prev.$o < off + len) {
        hasAny = true;
        if (prev.$es !== undefined) {
          es = prev.$es;
          break;
        }
      }
    }
  }
  if (!hasAny) return;
  for (let i = 0; i < len; i++) {
    const val = buf[off + i];
    if (val !== null && typeof val === "object") {
      boxes.set(
        val,
        es !== undefined
          ? { $b: buf, $o: off + i, $es: es }
          : { $b: buf, $o: off + i },
      );
    }
  }
};

// slice_sort_val(buf, off, len, isLess, cmpFn): monomorphic direct (non-indirect)
// host-delegated `slice::sort*` / `slice::sort_unstable*` with zero `isIndirect`
// branches and zero `_boxes` checks. Uses a spec-stable zero-alloc find-then-shift
// insertion sort for `len <= 16` (leaving `buf` an exact valid permutation on
// comparator throw with live interior mutability and full re-entrancy), and an
// iterative bottom-up merge sort over an element-slot array for `len > 16`.
globalThis.__rt.slice_sort_val = (buf, off, len, isLess, cmpFn) => {
  if (len < 2) return;
  if (len === 2) {
    const r0 = { $b: buf, $o: off };
    const r1 = { $b: buf, $o: off + 1 };
    if (cmpFn(isLess, r1, r0)) {
      const v0 = buf[off];
      buf[off] = buf[off + 1];
      buf[off + 1] = v0;
    }
    return;
  }
  if (len <= 16) {
    const end = off + len;
    for (let i = off + 1; i < end; i++) {
      const ri = { $b: buf, $o: i };
      if (cmpFn(isLess, ri, { $b: buf, $o: i - 1 })) {
        let j = i - 2;
        while (j >= off) {
          if (!cmpFn(isLess, ri, { $b: buf, $o: j })) break;
          j--;
        }
        const tmp = buf[i];
        for (let k = i; k > j + 1; k--) buf[k] = buf[k - 1];
        buf[j + 1] = tmp;
      }
    }
    return;
  }
  let sorted = true;
  let prev = { $b: buf, $o: off };
  for (let i = off + 1, end = off + len; i < end; i++) {
    const cur = { $b: buf, $o: i };
    if (cmpFn(isLess, cur, prev)) {
      sorted = false;
      break;
    }
    prev = cur;
  }
  if (sorted) return;
  let a = new Array(len);
  for (let i = 0; i < len; i++) a[i] = { $b: buf, $o: off + i };
  let changed = false;
  const RUN = 16;
  for (let start = 0; start < len; start += RUN) {
    const end = start + RUN < len ? start + RUN : len;
    for (let i = start + 1; i < end; i++) {
      const ri = a[i];
      let j = i - 1;
      if (cmpFn(isLess, ri, a[j])) {
        changed = true;
        a[j + 1] = a[j];
        j--;
        while (j >= start && cmpFn(isLess, ri, a[j])) {
          a[j + 1] = a[j];
          j--;
        }
        a[j + 1] = ri;
      }
    }
  }
  let b = new Array(len);
  for (let w = RUN; w < len; w *= 2) {
    for (let lo = 0; lo < len; lo += 2 * w) {
      const mid = lo + w < len ? lo + w : len;
      const hi = lo + 2 * w < len ? lo + 2 * w : len;
      let i = lo;
      let j = mid;
      let k = lo;
      if (mid < hi && cmpFn(isLess, a[mid], a[mid - 1])) {
        changed = true;
        while (i < mid && j < hi) {
          b[k++] = cmpFn(isLess, a[j], a[i]) ? a[j++] : a[i++];
        }
      }
      while (i < mid) b[k++] = a[i++];
      while (j < hi) b[k++] = a[j++];
    }
    const t = a;
    a = b;
    b = t;
  }
  if (!changed) return;
  const isTyped = ArrayBuffer.isView(buf) && !(buf instanceof DataView);
  const tmp = isTyped ? new buf.constructor(len) : new Array(len);
  for (let i = 0; i < len; i++) tmp[i] = buf[a[i].$o];
  if (isTyped) {
    buf.set(tmp, off);
  } else {
    for (let i = 0; i < len; i++) buf[off + i] = tmp[i];
  }
};

// slice_sort_ind(buf, off, len, isLess, cmpFn): monomorphic indirect
// host-delegated `slice::sort*` / `slice::sort_unstable*` passing element object
// references directly to `cmpFn` with zero slot wrapper allocations.
globalThis.__rt.slice_sort_ind = (buf, off, len, isLess, cmpFn) => {
  if (len < 2) return;
  // Chunk reads alias their source slots. Compare the live views (including any
  // interior mutations), then save the values before overwriting their storage.
  // Follow only layers created by chunking or projecting POD fields as arrays.
  // An array-valued reference inside a row must stay a reference.
  let depth = 0;
  if (globalThis.__rt._chunk_view_of !== null || globalThis.__rt._pod_view_of !== null) {
    let storage = buf;
    for (;;) {
      const element = globalThis.__rt._element_view_of !== null
        ? globalThis.__rt._element_view_of.get(storage) : undefined;
      if (element !== undefined) storage = element.buf;
      const chunk = globalThis.__rt._chunk_view_of !== null
        ? globalThis.__rt._chunk_view_of.get(storage) : undefined;
      if (chunk === undefined) break;
      storage = chunk.buf;
      depth++;
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pod = globalThis.__rt._pod_view_of.get(storage);
      if (pod !== undefined && pod.arrayRows === true) depth++;
    }
  }
  function snapshot(row, levels) {
    // A borrowed typed array may override slice() to return another view.
    const copy = new Array(row.length);
    for (let i = 0; i < copy.length; i++) {
      copy[i] = levels === 1 ? row[i] : snapshot(row[i], levels - 1);
    }
    return copy;
  }
  if (len === 2) {
    const v0 = buf[off];
    const v1 = buf[off + 1];
    if (cmpFn(isLess, v1, v0)) {
      const saved = depth ? snapshot(v0, depth) : v0;
      buf[off] = v1;
      buf[off + 1] = saved;
      globalThis.__rt.sync_boxes(buf, off, 2);
    }
    return;
  }
  if (len <= 16) {
    const end = off + len;
    let changed = false;
    try {
      for (let i = off + 1; i < end; i++) {
        const vi = buf[i];
        if (cmpFn(isLess, vi, buf[i - 1])) {
          let j = i - 2;
          while (j >= off) {
            if (!cmpFn(isLess, vi, buf[j])) break;
            j--;
          }
          changed = true;
          const saved = depth ? snapshot(vi, depth) : vi;
          for (let k = i; k > j + 1; k--) buf[k] = buf[k - 1];
          buf[j + 1] = saved;
        }
      }
    } finally {
      if (changed) globalThis.__rt.sync_boxes(buf, off, len);
    }
    return;
  }
  let sorted = true;
  for (let i = 1; i < len; i++) {
    if (cmpFn(isLess, buf[off + i], buf[off + i - 1])) {
      sorted = false;
      break;
    }
  }
  if (sorted) return;
  let a = new Array(len);
  for (let i = 0; i < len; i++) a[i] = buf[off + i];
  let changed = false;
  const RUN = 16;
  for (let start = 0; start < len; start += RUN) {
    const end = start + RUN < len ? start + RUN : len;
    for (let i = start + 1; i < end; i++) {
      const ri = a[i];
      let j = i - 1;
      if (cmpFn(isLess, ri, a[j])) {
        changed = true;
        a[j + 1] = a[j];
        j--;
        while (j >= start && cmpFn(isLess, ri, a[j])) {
          a[j + 1] = a[j];
          j--;
        }
        a[j + 1] = ri;
      }
    }
  }
  let b = new Array(len);
  for (let w = RUN; w < len; w *= 2) {
    for (let lo = 0; lo < len; lo += 2 * w) {
      const mid = lo + w < len ? lo + w : len;
      const hi = lo + 2 * w < len ? lo + 2 * w : len;
      let i = lo;
      let j = mid;
      let k = lo;
      if (mid < hi && cmpFn(isLess, a[mid], a[mid - 1])) {
        changed = true;
        while (i < mid && j < hi) {
          b[k++] = cmpFn(isLess, a[j], a[i]) ? a[j++] : a[i++];
        }
      }
      while (i < mid) b[k++] = a[i++];
      while (j < hi) b[k++] = a[j++];
    }
    const t = a;
    a = b;
    b = t;
  }
  if (!changed) return;
  if (depth) {
    for (let i = 0; i < len; i++) a[i] = snapshot(a[i], depth);
  }
  for (let i = 0; i < len; i++) buf[off + i] = a[i];
  globalThis.__rt.sync_boxes(buf, off, len);
};

// Byte strings store one UTF-8 byte per code unit, so lexicographic JS
// comparison preserves Rust byte order even for non-ASCII text.
globalThis.__rt.slice_sort_str = (buf, off, len, isNativeString) => {
  if (len < 2) return;
  if (!isNativeString) {
    if (len === 2) {
      const v0 = buf[off];
      const v1 = buf[off + 1];
      if (v1 < v0) {
        buf[off] = v1;
        buf[off + 1] = v0;
      }
      return;
    }
    if (len <= 16) {
      const end = off + len;
      for (let i = off + 1; i < end; i++) {
        const v = buf[i];
        if (v < buf[i - 1]) {
          let j = i - 1;
          buf[j + 1] = buf[j];
          j--;
          while (j >= off && v < buf[j]) {
            buf[j + 1] = buf[j];
            j--;
          }
          buf[j + 1] = v;
        }
      }
      return;
    }
    let sorted = true;
    for (let i = 1; i < len; i++) {
      if (buf[off + i] < buf[off + i - 1]) {
        sorted = false;
        break;
      }
    }
    if (sorted) return;
    let a = new Array(len);
    for (let i = 0; i < len; i++) a[i] = buf[off + i];
    let changed = false;
    const RUN = 16;
    for (let start = 0; start < len; start += RUN) {
      const end = start + RUN < len ? start + RUN : len;
      for (let i = start + 1; i < end; i++) {
        const vi = a[i];
        let j = i - 1;
        if (vi < a[j]) {
          changed = true;
          a[j + 1] = a[j];
          j--;
          while (j >= start && vi < a[j]) {
            a[j + 1] = a[j];
            j--;
          }
          a[j + 1] = vi;
        }
      }
    }
    let b = new Array(len);
    for (let w = RUN; w < len; w *= 2) {
      for (let lo = 0; lo < len; lo += 2 * w) {
        const mid = lo + w < len ? lo + w : len;
        const hi = lo + 2 * w < len ? lo + 2 * w : len;
        let i = lo;
        let j = mid;
        let k = lo;
        if (mid < hi && a[mid] < a[mid - 1]) {
          changed = true;
          let ai = a[i];
          let aj = a[j];
          for (;;) {
            if (aj < ai) {
              b[k++] = aj;
              if (++j === hi) break;
              aj = a[j];
            } else {
              b[k++] = ai;
              if (++i === mid) break;
              ai = a[i];
            }
          }
        }
        while (i < mid) b[k++] = a[i++];
        while (j < hi) b[k++] = a[j++];
      }
      const t = a;
      a = b;
      b = t;
    }
    if (!changed) return;
    for (let i = 0; i < len; i++) buf[off + i] = a[i];
    return;
  }
  if (len === 2) {
    const v0 = buf[off];
    const v1 = buf[off + 1];
    if (v1.s < v0.s) {
      buf[off] = v1;
      buf[off + 1] = v0;
      globalThis.__rt.sync_boxes(buf, off, 2);
    }
    return;
  }
  if (len <= 16) {
    const end = off + len;
    let changed = false;
    for (let i = off + 1; i < end; i++) {
      const v = buf[i];
      const sv = v.s;
      if (sv < buf[i - 1].s) {
        changed = true;
        let j = i - 1;
        buf[j + 1] = buf[j];
        j--;
        while (j >= off && sv < buf[j].s) {
          buf[j + 1] = buf[j];
          j--;
        }
        buf[j + 1] = v;
      }
    }
    if (changed) globalThis.__rt.sync_boxes(buf, off, len);
    return;
  }
  let sorted = true;
  for (let i = 1; i < len; i++) {
    if (buf[off + i].s < buf[off + i - 1].s) {
      sorted = false;
      break;
    }
  }
  if (sorted) return;
  let a = new Array(len);
  for (let i = 0; i < len; i++) a[i] = buf[off + i];
  let changed = false;
  const RUN = 16;
  for (let start = 0; start < len; start += RUN) {
    const end = start + RUN < len ? start + RUN : len;
    for (let i = start + 1; i < end; i++) {
      const vi = a[i];
      const si = vi.s;
      let j = i - 1;
      if (si < a[j].s) {
        changed = true;
        a[j + 1] = a[j];
        j--;
        while (j >= start && si < a[j].s) {
          a[j + 1] = a[j];
          j--;
        }
        a[j + 1] = vi;
      }
    }
  }
  let b = new Array(len);
  for (let w = RUN; w < len; w *= 2) {
    for (let lo = 0; lo < len; lo += 2 * w) {
      const mid = lo + w < len ? lo + w : len;
      const hi = lo + 2 * w < len ? lo + 2 * w : len;
      let i = lo;
      let j = mid;
      let k = lo;
      if (mid < hi && a[mid].s < a[mid - 1].s) {
        changed = true;
        let ai = a[i];
        let as = ai.s;
        let aj = a[j];
        let bs = aj.s;
        for (;;) {
          if (bs < as) {
            b[k++] = aj;
            if (++j === hi) break;
            aj = a[j];
            bs = aj.s;
          } else {
            b[k++] = ai;
            if (++i === mid) break;
            ai = a[i];
            as = ai.s;
          }
        }
      }
      while (i < mid) b[k++] = a[i++];
      while (j < hi) b[k++] = a[j++];
    }
    const t = a;
    a = b;
    b = t;
  }
  if (!changed) return;
  for (let i = 0; i < len; i++) buf[off + i] = a[i];
  globalThis.__rt.sync_boxes(buf, off, len);
};

// Host-delegated Unicode case mapping for `alloc::str::{to_lowercase,to_uppercase}`.
// `host_str_to_*` is called via `extern "C"` from `alloc/src/str.rs` (arguments and
// returns cross `bstr_out`/`bstr_in`); `bstr_to_*` lives in `06_utf8_bstr.js`.
globalThis.__rt.host_str_to_lowercase = (s) => s.toLowerCase();
globalThis.__rt.host_str_to_uppercase = (s) => s.toUpperCase();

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


// ---------------------------------------------------------------------------
// Compact constant-table decoders.
//
// Pure, self-contained decoders used to compact immutable constant arrays
// (`[u8; N]`, `[[u8; k]; N]`, `[u64; N]`, and `[(lo, hi); N]` range tables).
// ---------------------------------------------------------------------------

// Decodes an even-length hex string into a Uint8Array (`[u8; N]`).
globalThis.__rt.hex_u8 = (s) => {
  const n = s.length >>> 1;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const a = s.charCodeAt(i * 2);
    const b = s.charCodeAt(i * 2 + 1);
    out[i] = (((a & 15) + (a > 57 ? 9 : 0)) << 4) | ((b & 15) + (b > 57 ? 9 : 0));
  }
  return out;
};

// Decodes a hex string into an Array of `k`-byte Arrays (`[[u8; k]; N]`),
// e.g. `hex_u8_tuples("14305765", 2)` -> `[[20, 48], [87, 101]]`.
globalThis.__rt.hex_u8_tuples = (s, k) => {
  if (k <= 0) return [];
  const stride = k * 2;
  const n = (s.length / stride) | 0;
  const out = new Array(n);
  for (let i = 0, p = 0; i < n; i++) {
    const row = new Array(k);
    for (let j = 0; j < k; j++, p += 2) {
      const a = s.charCodeAt(p);
      const b = s.charCodeAt(p + 1);
      row[j] = (((a & 15) + (a > 57 ? 9 : 0)) << 4) | ((b & 15) + (b > 57 ? 9 : 0));
    }
    out[i] = row;
  }
  return out;
};

// Decodes concatenated 16-hex-char big-endian unsigned 64-bit chunks into an
// Array<BigInt> (`[u64; N]`), where each 16-char slice parses as
// `BigInt("0x" + slice)` (e.g. `"0000000000000001"` -> `BigInt(1)`).
globalThis.__rt.hex_u64 = (s) => {
  const n = s.length >>> 4;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = BigInt("0x" + s.slice(i * 16, i * 16 + 16));
  }
  return out;
};

// Decodes a 1-byte-aligned printable ASCII-varint-46 string into
// `Array<[number, number]>` (`[[lo, hi], ...]`).
//
// Alphabet: the 92 printable ASCII chars in 0x21..=0x7E excluding `"` (0x22)
// and `\` (0x5C), mapped contiguously to 0..=91:
//   0..=45  -> terminal base-46 digit `d`
//   46..=91 -> continuation base-46 digit `d - 46` (MSB-first / big-endian)
// Each decoded unsigned varint `v` is zigzag-decoded to a signed integer delta
// (`v % 2 === 1 ? -(v + 1) / 2 : v / 2`) and accumulated sequentially across
// `(lo, hi)` pairs starting from `cur = 0`: `lo = cur += d_lo; hi = cur += d_hi`.
globalThis.__rt.av46_pairs = (s) => {
  const out = [];
  const n = s.length;
  let i = 0;
  let cur = 0;
  const next = () => {
    let v = 0;
    while (i < n) {
      let d = s.charCodeAt(i++) - 33;
      if (d > 1) d--;
      if (d > 58) d--;
      if (d < 46) {
        v = v * 46 + d;
        break;
      }
      v = v * 46 + (d - 46);
    }
    return v % 2 === 1 ? -(v + 1) / 2 : v / 2;
  };
  while (i < n) {
    const lo = (cur += next());
    const hi = (cur += next());
    out.push([lo, hi]);
  }
  return out;
};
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
