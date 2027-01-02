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

