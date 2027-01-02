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

