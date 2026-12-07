// ---------------------------------------------------------------------------
// The string sink
// ---------------------------------------------------------------------------
//
// Building a `String` a character at a time through the heap works, but it
// spends an array element per byte and a UTF-8 encode per push. A sink is the
// direct route: a host-side string builder a `fmt::Write` implementation can
// push into, and one string at the end.
//
// The handle is an index rather than the builder itself, so the whole surface
// is `usize`-shaped and an `extern "C"` declaration can name it.
globalThis.__rt._sinks = [];
globalThis.__rt._sinks_free = [];

// sb_new() -> handle
globalThis.__rt.sb_new = () => {
  const sinks = globalThis.__rt._sinks;
  const free = globalThis.__rt._sinks_free;
  while (free.length > 0) {
    const h = free.pop();
    if (h < sinks.length && sinks[h] === undefined) {
      sinks[h] = "";
      return h;
    }
  }
  sinks.push("");
  return sinks.length - 1;
};

// sb_push(h, s): appends a `&str`, which is already a JavaScript string.
// Also handles reuse of a handle after `sb_take(h)` cleared its slot.
globalThis.__rt.sb_push = (h, s) => {
  const sinks = globalThis.__rt._sinks;
  const cur = sinks[h];
  sinks[h] = cur === undefined ? s : cur + s;
};

// sb_push_char(h, c): appends a `char`, which is a code point number.
globalThis.__rt.sb_push_char = (h, c) => {
  const sinks = globalThis.__rt._sinks;
  const cur = sinks[h];
  const ch = String.fromCodePoint(c);
  sinks[h] = cur === undefined ? ch : cur + ch;
};

// sb_take(h) -> string: the finished string, and the handle is spent.
globalThis.__rt.sb_take = (h) => {
  const sinks = globalThis.__rt._sinks;
  const text = sinks[h];
  if (text === undefined) return "";
  sinks[h] = undefined;
  const free = globalThis.__rt._sinks_free;
  if (h === sinks.length - 1) {
    sinks.pop();
    while (sinks.length > 0 && sinks[sinks.length - 1] === undefined) {
      sinks.pop();
    }
    if (sinks.length === 0) {
      free.length = 0;
    } else if (free.length > sinks.length) {
      let w = 0;
      for (let i = 0; i < free.length; i++) {
        if (free[i] < sinks.length) free[w++] = free[i];
      }
      free.length = w;
    }
  } else {
    free.push(h);
  }
  return text;
};

// ---------------------------------------------------------------------------
// Host collections
// ---------------------------------------------------------------------------
//
// `mires_js::collections::{HashMap, HashSet}` are one host `Map` each, and
// these are the whole of what they reach for. `hashbrown` cannot be compiled by
// this backend -- it scans sixteen control bytes as one wide integer and holds
// two element granularities in one allocation, and a heap block here is a
// JavaScript array of one element type -- so the table is the engine's.
//
// A map value is NOT the Rust value: it is the `Option<V>` object holding it,
// built on the Rust side. So nothing below knows what a Rust value looks like,
// `map_get` of a present key is always an object, and `insert`/`remove` move the
// old value out with `Option::replace`/`Option::take`. See CONTRACT.md, "Host
// collections".
//
// A key is a JavaScript value the `Map` compares with SameValueZero: a number, a
// BigInt, a boolean or a string. The backend refuses anything else at the call
// site, so nothing here validates.

// map_keys(m) -> `&[K]`: a snapshot of the keys, as a fat slice over a fresh
// array. Fresh because it is a snapshot: the map may change afterwards and the
// array must not notice.
globalThis.__rt.map_keys = (m) => {
  const keys = Array.from(m.keys());
  return { $b: keys, $o: 0, $l: keys.length };
};

// map_values(m) -> `&[&Option<V>]`: a snapshot of the stored `Option<V>`
// entries in the same insertion order as `map_keys`, eliminating per-entry
// `Map.has`/`Map.get` lookups during `HashMap::iter`.
globalThis.__rt.map_values = (m) => {
  const vals = Array.from(m.values());
  return { $b: vals, $o: 0, $l: vals.length };
};

// ---------------------------------------------------------------------------
// The executor (view-abi's `microtask` and `on_settled`)
// ---------------------------------------------------------------------------
//
// Baseline builds keep the poll loop and owner policy in safe Rust. Optimized
// builds hand one concrete future's poll and drop callbacks to the host drivers
// below. The shared primitives here are scheduling and Promise settlement.

// microtask(f): runs `f` after the current call stack unwinds and before the
// browser paints.
//
// `queueMicrotask` rather than a timer: the pinned runtime's own deferral is a
// microtask (`runHydrationEvents`), and a task woken during an update pass
// should resume in the same frame that woke it.
globalThis.__rt.microtask = (f) => {
  queueMicrotask(f);
};

// settled(value, f): calls `f(x, ok)` when `value` settles.
//
// The thenable test is `typeof v.then === "function"` and NOT the runtime's own
// `"then" in v`. Upstream's is a property test, so a thenable whose `then` is
// inherited or is not callable passes it and then throws where it is called;
// this one refuses to call what is not callable. The difference is recorded in
// CONTRACT-DOM 14.9 and this is the safer half of it, which matters more here
// because the value comes from a declared interface rather than from a fetcher
// the runtime wrote.
//
// A non-thenable settles IMMEDIATELY and successfully, so awaiting a plain
// value works and costs one microtask. It is not called synchronously: a future
// that resolved without suspending would otherwise run inside its own first
// poll, which is the one place an executor must not run user code.
//
// The rejection arm delivers the reason as a value with `ok === false` rather
// than letting it stay a rejection. The pinned runtime has no asynchronous
// error path at all -- `catchError` and `ErrorBoundary` are synchronous
// try/catch -- so a rejection reaches nothing and becomes a host-level
// unhandled rejection (CONTRACT-DOM 14.4). Handing it to `f` puts it back
// inside the poll, where Rust sees an `Err`.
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

// A typed Uint8Array operation with complete capability and fallback accounting. The native path
// emits unpadded Base64URL directly. The compatibility path chunks the variadic conversion to
// avoid argument limits, then normalizes ordinary Base64 to the same result.
globalThis.__rt.host_base64url = (bytes) => {
  if (typeof bytes.toBase64 === "function") {
    return bytes.toBase64({ alphabet: "base64url", omitPadding: true });
  }
  let binary = "";
  for (let offset = 0; offset < bytes.length; offset += 32768) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 32768));
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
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

// Drives one concrete Rust Future without a Rust task allocation. `poll` and `drop` are
// monomorphic callbacks emitted by the backend. `run` optionally restores a captured owner.
globalThis.__rt.host_spawn = (future, poll, drop, defer, owner, run, cleanup) => {
  const state = { future, scheduled: false, polling: false, done: false, cancelled: false };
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
    if (state.done || state.cancelled || state.scheduled) return;
    state.scheduled = true;
    queueMicrotask(step);
  };
  const waker = globalThis.__rt.host_local_waker(schedule);
  const step = () => {
    if (state.done || state.polling) return;
    state.scheduled = false;
    state.polling = true;
    try {
      const pollAndFinish = () => {
        const ready = poll(state, waker);
        if (ready || state.cancelled) finish();
      };
      if (run === undefined) pollAndFinish();
      else run(owner, pollAndFinish);
    } catch (error) {
      // A thrown poll is terminal too. Release the pinned future before propagating the host
      // error, under the same owner that ran the poll. `finish` is idempotent, so a throwing drop
      // reached from the ready path is not run twice here.
      if (run === undefined) finish();
      else run(owner, finish);
      throw error;
    } finally {
      state.polling = false;
    }
  };
  if (cleanup !== undefined && owner != null) {
    run(owner, () => cleanup(() => {
      if (state.done || state.cancelled) return;
      state.cancelled = true;
      // A pinned future cannot be dropped while its poll holds a mutable borrow.
      if (!state.polling) run(owner, finish);
    }));
  }
  if (defer) schedule();
  else step();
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
      const ukey = Symbol.for("rustc_codegen_js.unwind-state.v1");
      const ust = globalThis[ukey];
      const savedUnwind = ust ? ust.d : 0;
      try {
        const settled = poll(state, waker);
        if (settled.TAG !== "Ready") return;
        const result = settled._0;
        finish();
        (result.TAG === "Ok" ? resolve : reject)(result._0);
      } catch (error) {
        if (ust) ust.d = savedUnwind;
        // Promise executors turn throws into rejections, but first release the Rust future. This
        // keeps captured values from leaking and preserves drop-before-settle ordering.
        try {
          finish();
        } catch (dropError) {
          if (ust) ust.d = savedUnwind;
          reject(dropError);
          return;
        }
        reject(error);
      } finally {
        if (ust) ust.d = savedUnwind;
        state.polling = false;
      }
    };
    step();
  });

// A proven nonsuspending generated coroutine cannot observe this waker. Keep the original poll
// and drop callbacks, including exception priority and Promise adoption, without scheduler state.
globalThis.__rt.host_future_ready = (future, poll, drop) =>
  new Promise((resolve, reject) => {
    const state = { future };
    let result;
    try {
      result = poll(state, globalThis.__rt.host_local_waker(() => {}))._0;
    } finally {
      try {
        if (drop !== undefined) drop(state);
      } finally {
        state.future = undefined;
      }
    }
    (result.TAG === "Ok" ? resolve : reject)(result._0);
  });

// Opt-in continuation trial: keep the concrete Rust state machine and exact poll/drop callbacks,
// but let one native async function own suspension and resumption. Synchronous and repeated wakes
// are coalesced exactly like host_future_promise; a late wake after completion is ignored.
globalThis.__rt.host_future_async = async (future, poll, drop) => {
  const state = { future, done: false, notified: false, resume: undefined };
  const finish = () => {
    if (state.done) return;
    state.done = true;
    state.resume = undefined;
    try {
      if (drop !== undefined) drop(state);
    } finally {
      state.future = undefined;
    }
  };
  const schedule = () => {
    if (state.done || state.notified) return;
    state.notified = true;
    const resume = state.resume;
    state.resume = undefined;
    if (resume !== undefined) resume();
  };
  const waker = globalThis.__rt.host_local_waker(schedule);
  try {
    while (true) {
      state.notified = false;
      const settled = poll(state, waker);
      if (settled.TAG === "Ready") {
        const result = settled._0;
        if (result.TAG === "Ok") return result._0;
        throw result._0;
      }
      if (state.notified) {
        await undefined;
      } else {
        await new Promise((resume) => {
          state.resume = resume;
          if (state.notified) {
            state.resume = undefined;
            resume();
          }
        });
      }
    }
  } finally {
    finish();
  }
};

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
// fresh exact-length `Uint8Array` (mires-js `JsUint8Array::from_slice`). One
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
    "rustc_codegen_js: this value is not a Rust byte slice, so it cannot be copied into a Uint8Array",
  ));
};

// u8array_length(view): the length of a `Uint8Array` from its internal slots
// (mires-js `JsUint8Array::len`), so an own `length` property cannot shadow
// it. A detached view has length zero. No host code runs: anything that is not
// a `Uint8Array` -- a Proxy, another typed array, a host value a declaration
// mistyped -- is refused with the same `TypeError` a mismatched host read
// raises (`rcgjs.host.badread`), so cleanup still runs on the way out.
globalThis.__rt.u8array_length = (view) => {
  const typed = globalThis.__rt._typed_array;
  if (Reflect.apply(typed.tag, view, []) !== "Uint8Array") {
    throw new TypeError("host value does not match its Rust representation");
  }
  return Reflect.apply(typed.length, view, []);
};

// u8array_into_bytes(src, dst): a `Uint8Array`'s bytes written into the Rust
// byte slice `dst` (mires-js `JsUint8Array::copy_to_slice` and `to_vec`, which
// size `dst` from `u8array_length`). The lengths are checked again here, from
// the internal slots, so the helper is fail-closed on its own: a mismatch
// aborts before anything is written. The writes are the element stores Rust
// itself would make, so the storage keeps its element type, and nothing
// aliases `src` afterwards.
globalThis.__rt.u8array_into_bytes = (src, dst) => {
  const len = dst.$l;
  if (globalThis.__rt.u8array_length(src) !== len) {
    throw __rt.abort_error(new Error(
      "rustc_codegen_js: a Uint8Array does not hold as many bytes as its Rust destination",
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

// slice_sort_val(buf, off, len, isLess, cmpFn): monomorphic direct (non-indirect)
// host-delegated `slice::sort*` / `slice::sort_unstable*` with zero `isIndirect`
// branches and zero `_boxes` checks. Uses a spec-stable zero-alloc find-then-shift
// insertion sort for `len <= 16` (leaving `buf` an exact valid permutation on
// comparator throw with live interior mutability and full re-entrancy), and an
// iterative bottom-up merge sort over an `Int32Array` index array for `len > 16`.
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
  if (len > RUN) {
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
  if (len === 2) {
    const v0 = buf[off];
    const v1 = buf[off + 1];
    if (cmpFn(isLess, v1, v0)) {
      buf[off] = v1;
      buf[off + 1] = v0;
      const boxes = globalThis.__rt._boxes;
      if (boxes !== null) {
        if (v1 !== null && typeof v1 === "object") {
          const p1 = boxes.get(v1);
          boxes.set(
            v1,
            p1 !== undefined && p1.$b === buf && p1.$es !== undefined
              ? { $b: buf, $o: off, $es: p1.$es }
              : { $b: buf, $o: off },
          );
        }
        if (v0 !== null && typeof v0 === "object") {
          const p0 = boxes.get(v0);
          boxes.set(
            v0,
            p0 !== undefined && p0.$b === buf && p0.$es !== undefined
              ? { $b: buf, $o: off + 1, $es: p0.$es }
              : { $b: buf, $o: off + 1 },
          );
        }
      }
    }
    return;
  }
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
  if (len > RUN) {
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
  }
  if (!changed) return;
  const boxes = globalThis.__rt._boxes;
  if (boxes !== null) {
    for (let i = 0; i < len; i++) {
      const val = a[i];
      buf[off + i] = val;
      if (val !== null && typeof val === "object") {
        const prev = boxes.get(val);
        boxes.set(
          val,
          prev !== undefined && prev.$b === buf && prev.$es !== undefined
            ? { $b: buf, $o: off + i, $es: prev.$es }
            : { $b: buf, $o: off + i },
        );
      }
    }
  } else {
    for (let i = 0; i < len; i++) buf[off + i] = a[i];
  }
};

// slice_sort_str(buf, off, len, isNativeString): specialized spec-stable sort
// for `&str` (`isNativeString == false`, byte-string code units) and NativeString
// `{ s, cap }` (`isNativeString == true`) under `Ord::lt` (`js-str=bytes`,
// `!fat_str`). Compares strings directly via `<` with zero indirect comparator
// calls and zero slot wrapper allocations.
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
      if (globalThis.__rt._boxes !== null && globalThis.__rt._blk_get(buf) !== undefined) {
        globalThis.__rt._boxes.set(v1, { $b: buf, $o: off });
        globalThis.__rt._boxes.set(v0, { $b: buf, $o: off + 1 });
      }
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
    if (changed && globalThis.__rt._boxes !== null && globalThis.__rt._blk_get(buf) !== undefined) {
      for (let i = 0; i < len; i++) {
        const val = buf[off + i];
        if (val !== null && typeof val === "object") {
          globalThis.__rt._boxes.set(val, { $b: buf, $o: off + i });
        }
      }
    }
    return;
  }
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
  if (globalThis.__rt._boxes !== null && globalThis.__rt._blk_get(buf) !== undefined) {
    for (let i = 0; i < len; i++) {
      const val = a[i];
      buf[off + i] = val;
      if (val !== null && typeof val === "object") {
        globalThis.__rt._boxes.set(val, { $b: buf, $o: off + i });
      }
    }
  } else {
    for (let i = 0; i < len; i++) buf[off + i] = a[i];
  }
};

// slice_sort(buf, off, len, isLess, cmpFn, isIndirect): backward-compatible
// dispatcher over `slice_sort_val` / `slice_sort_ind`.
globalThis.__rt.slice_sort = (buf, off, len, isLess, cmpFn, isIndirect) =>
  isIndirect
    ? globalThis.__rt.slice_sort_ind(buf, off, len, isLess, cmpFn)
    : globalThis.__rt.slice_sort_val(buf, off, len, isLess, cmpFn);

// Host-delegated Unicode case mapping for `alloc::str::{to_lowercase,to_uppercase}`.
// `host_str_to_*` is called via `extern "C"` from `alloc/src/str.rs` (arguments and
// returns already cross `bstr_out`/`bstr_in` under `js-str=bytes`); `str_to_*` /
// `bstr_to_*` are used directly by native String lowering with an ASCII fast path.
globalThis.__rt._str_wf = (s) => {
  if (typeof s.toWellFormed === "function") return s.toWellFormed();
  let out = null;
  let from = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if ((c & 0xf800) !== 0xd800) continue;
    if (c < 0xdc00 && i + 1 < s.length && (s.charCodeAt(i + 1) & 0xfc00) === 0xdc00) {
      i++;
      continue;
    }
    out = (out === null ? "" : out) + s.slice(from, i) + String.fromCharCode(0xfffd);
    from = i + 1;
  }
  return out === null ? s : out + s.slice(from);
};
globalThis.__rt.host_str_to_lowercase = (s) => s.toLowerCase();
globalThis.__rt.host_str_to_uppercase = (s) => s.toUpperCase();
globalThis.__rt.str_to_lowercase = (s) => globalThis.__rt._str_wf(s).toLowerCase();
globalThis.__rt.str_to_uppercase = (s) => globalThis.__rt._str_wf(s).toUpperCase();
globalThis.__rt.bstr_to_lowercase = (s) =>
  globalThis.__rt._bstr_is_ascii(s)
    ? s.toLowerCase()
    : globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toLowerCase());
globalThis.__rt.bstr_to_uppercase = (s) =>
  globalThis.__rt._bstr_is_ascii(s)
    ? s.toUpperCase()
    : globalThis.__rt.bstr_in(globalThis.__rt.bstr_out(s).toUpperCase());

