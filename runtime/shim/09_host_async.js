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

