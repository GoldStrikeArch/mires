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


