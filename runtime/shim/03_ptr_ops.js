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
globalThis.__rt.offset_from = (a, b) => {
  if (a === b) return 0;
  if (
    a !== null && b !== null && typeof a === "object" && typeof b === "object" &&
    a.$b !== undefined && a.$b === b.$b &&
    a.$pr === undefined && b.$pr === undefined &&
    a.$w === undefined && b.$w === undefined
  ) {
    return a.$o === b.$o ? 0 : a.$o - b.$o;
  }
  if (typeof a === "number" && globalThis.__rt._live_addrs !== null && a >= 4096) {
    a = globalThis.__rt.resolve_addr(a);
  }
  if (typeof b === "number" && globalThis.__rt._live_addrs !== null && b >= 4096) {
    b = globalThis.__rt.resolve_addr(b);
  }
  if (typeof a === "number" || typeof b === "number") return a - b;
  if (a === null || b === null || (a === undefined && b === undefined)) return 0;
  while (a !== null && typeof a === "object" && a.$pr !== undefined && a.$ps === undefined) a = a.$pr;
  while (b !== null && typeof b === "object" && b.$pr !== undefined && b.$ps === undefined) b = b.$pr;
  if (a.$b === b.$b && a.$w === undefined && b.$w === undefined) return a.$o === b.$o ? 0 : a.$o - b.$o;
  const unwrap = (p) => {
    const w = p.$w !== undefined ? p.$w : 1;
    if (globalThis.__rt._element_view_of !== null && p.$b !== null && typeof p.$b === "object") {
      const ev = globalThis.__rt._element_view_of.get(p.$b);
      if (ev !== undefined) {
        return {
          buf: ev.buf,
          off: p.$s !== undefined ? ev.off * p.$s + p.$o : ev.off + p.$o,
          w,
        };
      }
      if (p.$w === undefined && globalThis.__rt._boxed.has(p.$b)) {
        const held = p.$b[0];
        if (held !== null && typeof held === "object") {
          const bev = globalThis.__rt._element_view_of.get(held);
          if (bev !== undefined) {
            return { buf: bev.buf, off: bev.off + p.$o * bev.n, w: bev.n };
          }
        }
      }
    }
    return { buf: p.$b, off: p.$o, w };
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
      ua = { buf: ub.buf, off: a.$o * ub.buf.length, w: ub.w };
    } else if (bHeld === ua.buf && (Array.isArray(ua.buf) || ArrayBuffer.isView(ua.buf))) {
      ub = { buf: ua.buf, off: b.$o * ua.buf.length, w: ua.w };
    }
  }
  if (ua.buf === ub.buf) {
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
// equal exactly when `===` said so -- which is why a `buf` has to be there
// before the fields are compared. Without that test two unrelated records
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
  if (typeof a === "object" && typeof b === "object" &&
      a.$b === b.$b && typeof a.$b === "object" && a.$b !== null &&
      a.$s === b.$s && a.$w === b.$w && a.$es === b.$es) {
    if (a.$pr === undefined && b.$pr === undefined) {
      if (a.$o === b.$o) return true;
      if (
        a.$bo === undefined && b.$bo === undefined &&
        typeof a.$o === "number" && typeof b.$o === "number" &&
        (!_has_views || a.$b[globalThis.__rt._view_sym] === undefined)
      ) {
        if (a.$o >= 0 && b.$o >= 0 && a.$o <= a.$b.length && b.$o <= a.$b.length) return false;
        let step;
        if (a.$s !== undefined) step = 1;
        else if (a.$es !== undefined) step = a.$es;
        else if (ArrayBuffer.isView(a.$b) && a.$b.BYTES_PER_ELEMENT) step = a.$b.BYTES_PER_ELEMENT;
        else {
          const blk = globalThis.__rt._blk_get(a.$b);
          step = blk !== undefined ? blk.es : 1;
        }
        return (Math.imul(a.$o, step) >>> 0) === (Math.imul(b.$o, step) >>> 0);
      }
      return false;
    }
    if (a.$pr === b.$pr && a.$o === b.$o) return true;
  }
  return _ptr_eq_slow(a, b);
};
function _ptr_eq_slow(a, b) {
  if (typeof a === "number" && globalThis.__rt._live_addrs !== null && a >= 4096) {
    a = globalThis.__rt.resolve_addr(a);
  }
  if (typeof b === "number" && globalThis.__rt._live_addrs !== null && b >= 4096) {
    b = globalThis.__rt.resolve_addr(b);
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
  if (globalThis.__rt._bv !== null) return globalThis.__rt._bv.ptr_eq(a, b);
  if (aNum || bNum) {
    let p = aNum ? b : a;
    if (!("$b" in p)) return false;
    while (p.$pr !== undefined) p = p.$pr;
    const hasBo = p.$bo !== undefined;
    let pb = p.$b, po = hasBo ? p.$bo : (typeof p.$o === "number" ? p.$o : 0);
    let ps = hasBo || p.$s !== undefined ? 1 : p.$es !== undefined ? p.$es : 1;
    let inBytes = hasBo || p.$s !== undefined;
    if (globalThis.__rt._field_view_of !== null && typeof pb === "object" && pb !== null) {
      const fvo = globalThis.__rt._field_view_of.get(pb);
      if (fvo !== undefined) {
        if (fvo.bo !== undefined) {
          po = (inBytes ? po : po * ps) + fvo.bo;
          ps = 1;
          inBytes = true;
          pb = fvo.obj;
        } else if (fvo.f && typeof fvo.obj === "object" && fvo.obj !== null && Object.prototype.hasOwnProperty.call(fvo.obj, fvo.key)) {
          const held = fvo.obj[fvo.key];
          if (held !== null && typeof held === "object") {
            pb = held;
          } else {
            pb = fvo.obj;
          }
        } else if (inBytes || po === 0) {
          pb = fvo.obj;
        }
      }
    }
    if (globalThis.__rt._unscale_refuse_of !== null && typeof pb === "object" && pb !== null) {
      const ur = globalThis.__rt._unscale_refuse_of.get(pb);
      if (ur !== undefined) { po = ur.off + po * ur.size; ps = 1; inBytes = true; pb = ur.buf; }
    }
    if (globalThis.__rt._scalar_view_of !== null && typeof pb === "object" && pb !== null) {
      const psv = globalThis.__rt._scalar_view_of.get(pb);
      if (psv !== undefined) { po = po * psv.size + psv.phase; ps = 1; inBytes = true; pb = psv.buf; }
    }
    if (globalThis.__rt._region_of !== null && typeof pb === "object" && pb !== null) {
      const reg = globalThis.__rt._region_of.get(pb);
      if (reg !== undefined) { po = reg.byteBase + (inBytes ? po : po * reg.es); ps = 1; inBytes = true; pb = reg.addrBuf; }
    }
    if (_has_boxed && typeof pb === "object" && pb !== null && globalThis.__rt._boxed.has(pb)) {
      const held = pb[0];
      if (held !== null && typeof held === "object") pb = held;
    }
    while (typeof pb === "object" && pb !== null && globalThis.__rt._boxes !== null) {
      const slot = globalThis.__rt._boxes.get(pb);
      if (slot === undefined || slot.$b === pb || slot.$b[slot.$o] !== pb || (_has_boxed && globalThis.__rt._boxed.has(slot.$b))) break;
      const curBytes = inBytes ? po : po * ps;
      if (slot.$bo !== undefined) {
        po = curBytes + slot.$bo;
        ps = 1;
        inBytes = true;
      } else {
        const blk = globalThis.__rt._blk_get(slot.$b);
        const sStep = slot.$s !== undefined ? 1 : (blk !== undefined ? blk.es : (slot.$es !== undefined ? slot.$es : 1));
        po = curBytes + (typeof slot.$o === "number" ? slot.$o * sStep : 0);
        ps = 1;
        inBytes = true;
      }
      pb = slot.$b;
    }
    let base = typeof pb === "number" ? pb : globalThis.__rt._dangling_of.get(pb);
    if (base === undefined && pb !== null && typeof pb === "object") {
      base = globalThis.__rt._addrs.get(pb);
      if (base !== undefined) {
        const blk = globalThis.__rt._blk_get(pb);
        if (blk !== undefined && !inBytes && p.$es === undefined) ps = blk.es;
        else if (!inBytes && p.$es === undefined && ArrayBuffer.isView(pb) && pb.BYTES_PER_ELEMENT) ps = pb.BYTES_PER_ELEMENT;
      }
    }
    if (base === undefined) return false;
    return ((base + po * ps) >>> 0) === ((aNum ? a : b) >>> 0);
  }
  let l = a, r = b;
  const aSlot = "$b" in l;
  const bSlot = "$b" in r;
  if (globalThis.__rt._field_view_of !== null) {
    if (aSlot && l.$o === 0 && l.$s === undefined && l.$b !== null && typeof l.$b === "object") {
      const fv = globalThis.__rt._field_view_of.get(l.$b);
      if (fv !== undefined) l = { $b: fv.obj, $o: fv.key };
    }
    if (bSlot && r.$o === 0 && r.$s === undefined && r.$b !== null && typeof r.$b === "object") {
      const fv = globalThis.__rt._field_view_of.get(r.$b);
      if (fv !== undefined) r = { $b: fv.obj, $o: fv.key };
    }
    if (aSlot && bSlot && l.$b === r.$b && l.$o === r.$o && l.$s === r.$s && l.$w === r.$w && l.$es === r.$es) {
      return true;
    }
  }
  if (!aSlot && !bSlot) {
    if (globalThis.__rt._element_view_of === null) return false;
    const aEv = globalThis.__rt._element_view_of.get(l);
    const bEv = globalThis.__rt._element_view_of.get(r);
    if (aEv === undefined && bEv === undefined) return false;
    if (aEv !== undefined && bEv !== undefined) {
      return aEv.buf === bEv.buf && aEv.off === bEv.off;
    }
    const ev = aEv !== undefined ? aEv : bEv;
    const other = aEv !== undefined ? r : l;
    return ev.buf === other && ev.off === 0;
  }
  if (!aSlot) {
    let rp = r;
    while (rp.$pr !== undefined) rp = rp.$pr;
    if (rp.$f !== undefined && rp.$s === undefined && rp.$w === undefined && rp.$b !== null && typeof rp.$b === "object" && Object.prototype.hasOwnProperty.call(rp.$b, rp.$o) && rp.$b[rp.$o] === l) {
      return true;
    }
    const ev = globalThis.__rt._element_view_of !== null ? globalThis.__rt._element_view_of.get(l) : undefined;
    if (ev !== undefined) {
      l = ev.es !== undefined && ev.es > 1
        ? { $b: ev.buf, $o: ev.off, $es: ev.es }
        : { $b: ev.buf, $o: ev.off };
    } else if (globalThis.__rt._boxes !== null) {
      const slot = globalThis.__rt._boxes.get(l);
      if (slot !== undefined && slot.$b[slot.$o] === l) {
        const block = globalThis.__rt._blk_get(slot.$b);
        l = block !== undefined && block.es > 1 ? { $b: slot.$b, $o: slot.$o, $es: block.es } : slot;
      }
    }
  }
  if (!bSlot) {
    let lp = l;
    while (lp.$pr !== undefined) lp = lp.$pr;
    if (lp.$f !== undefined && lp.$s === undefined && lp.$w === undefined && lp.$b !== null && typeof lp.$b === "object" && Object.prototype.hasOwnProperty.call(lp.$b, lp.$o) && lp.$b[lp.$o] === r) {
      return true;
    }
    const ev = globalThis.__rt._element_view_of !== null ? globalThis.__rt._element_view_of.get(r) : undefined;
    if (ev !== undefined) {
      r = ev.es !== undefined && ev.es > 1
        ? { $b: ev.buf, $o: ev.off, $es: ev.es }
        : { $b: ev.buf, $o: ev.off };
    } else if (globalThis.__rt._boxes !== null) {
      const slot = globalThis.__rt._boxes.get(r);
      if (slot !== undefined && slot.$b[slot.$o] === r) {
        const block = globalThis.__rt._blk_get(slot.$b);
        r = block !== undefined && block.es > 1 ? { $b: slot.$b, $o: slot.$o, $es: block.es } : slot;
      }
    }
  }
  if (!("$b" in l) || !("$b" in r)) return false;
  while (l.$pr !== undefined) l = l.$pr;
  while (r.$pr !== undefined) r = r.$pr;
  let lHasBo = l.$bo !== undefined;
  let lb = l.$b, lo = lHasBo ? l.$bo : (typeof l.$o === "number" ? l.$o : 0), lKey = lHasBo || typeof l.$o !== "number" ? l.$o : undefined;
  let lInB = lHasBo || l.$s !== undefined, lEs = l.$s !== undefined ? l.$s : l.$es, lFlat = 1, lPev = undefined, lPevOff = 0;
  let rHasBo = r.$bo !== undefined;
  let rb = r.$b, ro = rHasBo ? r.$bo : (typeof r.$o === "number" ? r.$o : 0), rKey = rHasBo || typeof r.$o !== "number" ? r.$o : undefined;
  let rInB = rHasBo || r.$s !== undefined, rEs = r.$s !== undefined ? r.$s : r.$es, rFlat = 1, rPev = undefined, rPevOff = 0;
  while (typeof lb === "object" && lb !== null) {
    if (globalThis.__rt._chunk_view_of !== null) {
      const cv = globalThis.__rt._chunk_view_of.get(lb);
      if (cv !== undefined) {
        if (lInB) {
          const elemEs = cv.es !== undefined ? cv.es : (lEs !== undefined && cv.width > 0 ? lEs / cv.width : undefined);
          lo = elemEs !== undefined ? lo + cv.off * elemEs : lo + cv.off;
        } else {
          lo = cv.off + lo * cv.width;
          if (lEs !== undefined && cv.width > 0) lEs = lEs / cv.width;
          else if (cv.es !== undefined) lEs = cv.es;
        }
        lb = cv.buf;
        continue;
      }
    }
    if (globalThis.__rt._pod_elem_view_of !== null) {
      const pev = globalThis.__rt._pod_elem_view_of.get(lb);
      if (pev !== undefined) {
        if (!lInB && lPev === undefined) { lPev = pev; lPevOff = lo; }
        if (pev.key !== undefined) { lKey = pev.key; lo = 0; }
        else lFlat *= pev.count;
        lb = pev.buf;
        continue;
      }
    }
    if (globalThis.__rt._pod_unelem_of !== null) {
      const pub = globalThis.__rt._pod_unelem_of.get(lb);
      if (pub !== undefined) {
        if (!lInB) {
          lo = pub.off + lo * pub.count;
          if (lEs !== undefined && pub.count > 0) lEs = lEs / pub.count;
        } else {
          const elemEs = lEs !== undefined && pub.count > 0 ? lEs / pub.count : undefined;
          lo = elemEs !== undefined ? lo + pub.off * elemEs : lo + pub.off;
        }
        lb = pub.buf;
        continue;
      }
    }
    if (globalThis.__rt._flatten_view_of !== null) {
      const fv = globalThis.__rt._flatten_view_of.get(lb);
      if (fv !== undefined) {
        lFlat *= fv.n;
        lb = fv.buf;
        continue;
      }
    }
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(lb);
      if (ev !== undefined) {
        const elemEs = ev.es !== undefined ? ev.es : lEs;
        lo = lInB && elemEs !== undefined ? lo + ev.off * elemEs : lo + ev.off;
        if (!lInB && ev.es !== undefined && lEs === undefined) lEs = ev.es;
        lb = ev.buf;
        continue;
      }
      if (lKey === undefined && globalThis.__rt._boxed.has(lb)) {
        const held = lb[0];
        const bev = held !== null && typeof held === "object"
          ? globalThis.__rt._element_view_of.get(held)
          : undefined;
        if (bev !== undefined) {
          const elemEs = bev.es !== undefined
            ? bev.es
            : (lEs !== undefined && bev.n > 0 ? lEs / bev.n : lEs);
          lo = lInB && elemEs !== undefined ? lo + bev.off * elemEs : bev.off + lo * bev.n;
          if (!lInB && elemEs !== undefined) lEs = elemEs;
          lb = bev.buf;
          continue;
        }
      }
    }
    if (globalThis.__rt._field_view_of !== null) {
      const fvo = globalThis.__rt._field_view_of.get(lb);
      if (fvo !== undefined) {
        if (fvo.bo !== undefined) {
          lo = (lInB ? lo : lo * (lEs !== undefined ? lEs : 1)) + fvo.bo;
          lInB = true;
          lHasBo = true;
          lb = fvo.obj;
          lKey = fvo.key;
          continue;
        }
        if (lInB || lo === 0) {
          lb = fvo.obj;
          lKey = fvo.key;
          continue;
        }
      }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(lb);
      if (pv !== undefined) {
        lb = pv.buf;
        continue;
      }
    }
    if (globalThis.__rt._sign_view_of !== null) {
      const sgn = globalThis.__rt._sign_view_of.get(lb);
      if (sgn !== undefined) {
        lb = sgn;
        continue;
      }
    }
    if (globalThis.__rt._scalar_view_of !== null) {
      const sv = globalThis.__rt._scalar_view_of.get(lb);
      if (sv !== undefined) {
        lo = lo * sv.size + sv.phase;
        lInB = true;
        if (lEs === undefined) lEs = 1;
        lb = sv.buf;
        continue;
      }
    }
    if (globalThis.__rt._unscale_refuse_of !== null) {
      const ur = globalThis.__rt._unscale_refuse_of.get(lb);
      if (ur !== undefined) {
        lo = ur.off + (lInB ? lo : lo * ur.size);
        lInB = true;
        lEs = ur.origScale !== undefined && !ur.isBv ? ur.origScale : 1;
        lb = ur.buf;
        continue;
      }
    }
    if (globalThis.__rt._region_of !== null) {
      const reg = globalThis.__rt._region_of.get(lb);
      if (reg !== undefined) {
        lo = reg.byteBase + (lInB ? lo : lo * reg.es);
        lInB = true;
        lEs = 1;
        lb = reg.addrBuf;
        continue;
      }
    }
    const blk = globalThis.__rt._blk_get(lb);
    if (blk !== undefined && blk.typed !== undefined && lb !== blk.typed && blk.hdr === undefined) {
      lInB = true;
      lEs = blk.es;
      lb = blk.typed;
      continue;
    }
    break;
  }
  while (typeof rb === "object" && rb !== null) {
    if (globalThis.__rt._chunk_view_of !== null) {
      const cv = globalThis.__rt._chunk_view_of.get(rb);
      if (cv !== undefined) {
        if (rInB) {
          const elemEs = cv.es !== undefined ? cv.es : (rEs !== undefined && cv.width > 0 ? rEs / cv.width : undefined);
          ro = elemEs !== undefined ? ro + cv.off * elemEs : ro + cv.off;
        } else {
          ro = cv.off + ro * cv.width;
          if (rEs !== undefined && cv.width > 0) rEs = rEs / cv.width;
          else if (cv.es !== undefined) rEs = cv.es;
        }
        rb = cv.buf;
        continue;
      }
    }
    if (globalThis.__rt._pod_elem_view_of !== null) {
      const pev = globalThis.__rt._pod_elem_view_of.get(rb);
      if (pev !== undefined) {
        if (!rInB && rPev === undefined) { rPev = pev; rPevOff = ro; }
        if (pev.key !== undefined) { rKey = pev.key; ro = 0; }
        else rFlat *= pev.count;
        rb = pev.buf;
        continue;
      }
    }
    if (globalThis.__rt._pod_unelem_of !== null) {
      const pub = globalThis.__rt._pod_unelem_of.get(rb);
      if (pub !== undefined) {
        if (!rInB) {
          ro = pub.off + ro * pub.count;
          if (rEs !== undefined && pub.count > 0) rEs = rEs / pub.count;
        } else {
          const elemEs = rEs !== undefined && pub.count > 0 ? rEs / pub.count : undefined;
          ro = elemEs !== undefined ? ro + pub.off * elemEs : ro + pub.off;
        }
        rb = pub.buf;
        continue;
      }
    }
    if (globalThis.__rt._flatten_view_of !== null) {
      const fv = globalThis.__rt._flatten_view_of.get(rb);
      if (fv !== undefined) {
        rFlat *= fv.n;
        rb = fv.buf;
        continue;
      }
    }
    if (globalThis.__rt._element_view_of !== null) {
      const ev = globalThis.__rt._element_view_of.get(rb);
      if (ev !== undefined) {
        const elemEs = ev.es !== undefined ? ev.es : rEs;
        ro = rInB && elemEs !== undefined ? ro + ev.off * elemEs : ro + ev.off;
        if (!rInB && ev.es !== undefined && rEs === undefined) rEs = ev.es;
        rb = ev.buf;
        continue;
      }
      if (rKey === undefined && globalThis.__rt._boxed.has(rb)) {
        const held = rb[0];
        const bev = held !== null && typeof held === "object"
          ? globalThis.__rt._element_view_of.get(held)
          : undefined;
        if (bev !== undefined) {
          const elemEs = bev.es !== undefined
            ? bev.es
            : (rEs !== undefined && bev.n > 0 ? rEs / bev.n : rEs);
          ro = rInB && elemEs !== undefined ? ro + bev.off * elemEs : bev.off + ro * bev.n;
          if (!rInB && elemEs !== undefined) rEs = elemEs;
          rb = bev.buf;
          continue;
        }
      }
    }
    if (globalThis.__rt._field_view_of !== null) {
      const fvo = globalThis.__rt._field_view_of.get(rb);
      if (fvo !== undefined) {
        if (fvo.bo !== undefined) {
          ro = (rInB ? ro : ro * (rEs !== undefined ? rEs : 1)) + fvo.bo;
          rInB = true;
          rHasBo = true;
          rb = fvo.obj;
          rKey = fvo.key;
          continue;
        }
        if (rInB || ro === 0) {
          rb = fvo.obj;
          rKey = fvo.key;
          continue;
        }
      }
    }
    if (globalThis.__rt._pod_view_of !== null) {
      const pv = globalThis.__rt._pod_view_of.get(rb);
      if (pv !== undefined) {
        rb = pv.buf;
        continue;
      }
    }
    if (globalThis.__rt._sign_view_of !== null) {
      const sgn = globalThis.__rt._sign_view_of.get(rb);
      if (sgn !== undefined) {
        rb = sgn;
        continue;
      }
    }
    if (globalThis.__rt._scalar_view_of !== null) {
      const sv = globalThis.__rt._scalar_view_of.get(rb);
      if (sv !== undefined) {
        ro = ro * sv.size + sv.phase;
        rInB = true;
        if (rEs === undefined) rEs = 1;
        rb = sv.buf;
        continue;
      }
    }
    if (globalThis.__rt._unscale_refuse_of !== null) {
      const ur = globalThis.__rt._unscale_refuse_of.get(rb);
      if (ur !== undefined) {
        ro = ur.off + (rInB ? ro : ro * ur.size);
        rInB = true;
        rEs = ur.origScale !== undefined && !ur.isBv ? ur.origScale : 1;
        rb = ur.buf;
        continue;
      }
    }
    if (globalThis.__rt._region_of !== null) {
      const reg = globalThis.__rt._region_of.get(rb);
      if (reg !== undefined) {
        ro = reg.byteBase + (rInB ? ro : ro * reg.es);
        rInB = true;
        rEs = 1;
        rb = reg.addrBuf;
        continue;
      }
    }
    const blk = globalThis.__rt._blk_get(rb);
    if (blk !== undefined && blk.typed !== undefined && rb !== blk.typed && blk.hdr === undefined) {
      rInB = true;
      rEs = blk.es;
      rb = blk.typed;
      continue;
    }
    break;
  }
  if (lb !== rb && globalThis.__rt._boxes !== null) {
    if (_has_boxed && typeof lb === "object" && lb !== null && globalThis.__rt._boxed.has(lb) && lb[0] !== null && typeof lb[0] === "object") {
      lb = lb[0];
    }
    if (_has_boxed && typeof rb === "object" && rb !== null && globalThis.__rt._boxed.has(rb) && rb[0] !== null && typeof rb[0] === "object") {
      rb = rb[0];
    }
    if (lb !== rb) {
      while (typeof lb === "object" && lb !== null) {
        const slot = globalThis.__rt._boxes.get(lb);
        if (slot === undefined || slot.$b === lb || slot.$b[slot.$o] !== lb || (_has_boxed && globalThis.__rt._boxed.has(slot.$b))) break;
        const lBlk = globalThis.__rt._blk_get(lb);
        const lStep = lInB ? 1 : (lEs !== undefined ? lEs : (lBlk !== undefined ? lBlk.es : (ArrayBuffer.isView(lb) && lb.BYTES_PER_ELEMENT ? lb.BYTES_PER_ELEMENT : 1)));
        const curBytes = lInB ? lo : (lo * lStep) / lFlat;
        if (slot.$bo !== undefined) {
          lo = curBytes + slot.$bo;
          lKey = slot.$o;
        } else {
          const sBlk = globalThis.__rt._blk_get(slot.$b);
          const sStep = slot.$s !== undefined ? 1 : (sBlk !== undefined ? sBlk.es : (slot.$es !== undefined ? slot.$es : 1));
          lo = curBytes + (typeof slot.$o === "number" ? slot.$o * sStep : 0);
          lKey = undefined;
        }
        lInB = true;
        lHasBo = true;
        lFlat = 1;
        lEs = undefined;
        lb = slot.$b;
        if (lb === rb) break;
      }
    }
    if (lb !== rb) {
      while (typeof rb === "object" && rb !== null) {
        const slot = globalThis.__rt._boxes.get(rb);
        if (slot === undefined || slot.$b === rb || slot.$b[slot.$o] !== rb || (_has_boxed && globalThis.__rt._boxed.has(slot.$b))) break;
        const rBlk = globalThis.__rt._blk_get(rb);
        const rStep = rInB ? 1 : (rEs !== undefined ? rEs : (rBlk !== undefined ? rBlk.es : (ArrayBuffer.isView(rb) && rb.BYTES_PER_ELEMENT ? rb.BYTES_PER_ELEMENT : 1)));
        const curBytes = rInB ? ro : (ro * rStep) / rFlat;
        if (slot.$bo !== undefined) {
          ro = curBytes + slot.$bo;
          rKey = slot.$o;
        } else {
          const sBlk = globalThis.__rt._blk_get(slot.$b);
          const sStep = slot.$s !== undefined ? 1 : (sBlk !== undefined ? sBlk.es : (slot.$es !== undefined ? slot.$es : 1));
          ro = curBytes + (typeof slot.$o === "number" ? slot.$o * sStep : 0);
          rKey = undefined;
        }
        rInB = true;
        rHasBo = true;
        rFlat = 1;
        rEs = undefined;
        rb = slot.$b;
        if (lb === rb) break;
      }
    }
  }
  if (lb === rb && typeof lb !== "number" && (lKey === rKey || (lHasBo && rHasBo) || (lHasBo && rKey === undefined) || (rHasBo && lKey === undefined))) {
    if (lKey !== undefined && lKey === rKey) {
      if (lHasBo && !rHasBo && !rInB && ro === 0 && l.$s === undefined) return true;
      if (rHasBo && !lHasBo && !lInB && lo === 0 && r.$s === undefined) return true;
    }
    if (lInB && rInB) return (lo >>> 0) === (ro >>> 0);
    if (!lInB && !rInB) return lo * rFlat === ro * lFlat;
    if (lInB) {
      const rBlk = globalThis.__rt._blk_get(rb);
      const outerEs = (lEs !== undefined && lEs > 0 ? lEs : (rBlk !== undefined ? rBlk.es : (ArrayBuffer.isView(rb) && rb.BYTES_PER_ELEMENT ? rb.BYTES_PER_ELEMENT : 1))) * lFlat;
      const rStep = rEs !== undefined && rEs > 0 ? rEs : outerEs / rFlat;
      return (lo >>> 0) === ((ro * rStep) >>> 0);
    }
    const lBlk = globalThis.__rt._blk_get(lb);
    const outerEs = (rEs !== undefined && rEs > 0 ? rEs : (lBlk !== undefined ? lBlk.es : (ArrayBuffer.isView(lb) && lb.BYTES_PER_ELEMENT ? lb.BYTES_PER_ELEMENT : 1))) * rFlat;
    const lStep = lEs !== undefined && lEs > 0 ? lEs : outerEs / lFlat;
    return ((lo * lStep) >>> 0) === (ro >>> 0);
  }
  const lFieldDirect = l.$f !== undefined && l.$s === undefined && l.$w === undefined && l.$b !== null && typeof l.$b === "object" && (!lInB || (lHasBo && lo === l.$bo));
  const rFieldDirect = r.$f !== undefined && r.$s === undefined && r.$w === undefined && r.$b !== null && typeof r.$b === "object" && (!rInB || (rHasBo && ro === r.$bo));
  if (lFieldDirect && rKey === undefined && !rInB && ro === 0 && _has_boxed && Object.prototype.hasOwnProperty.call(l.$b, l.$o)) {
    const rBoxed = globalThis.__rt._boxed.has(rb) ? rb[0] : (globalThis.__rt._boxed.has(r.$b) && rb === r.$b[0] ? rb : undefined);
    if (rBoxed !== undefined && l.$b[l.$o] === rBoxed) return true;
  }
  if (rFieldDirect && lKey === undefined && !lInB && lo === 0 && _has_boxed && Object.prototype.hasOwnProperty.call(r.$b, r.$o)) {
    const lBoxed = globalThis.__rt._boxed.has(lb) ? lb[0] : (globalThis.__rt._boxed.has(l.$b) && lb === l.$b[0] ? lb : undefined);
    if (lBoxed !== undefined && r.$b[r.$o] === lBoxed) return true;
  }
  if (globalThis.__rt._pod_elem_view_of !== null && (lPev !== undefined || rPev !== undefined)) {
    if (lPev !== undefined && !rInB && globalThis.__rt._pev_matches_slot(lPev, lPevOff, rb, rKey, ro)) return true;
    if (rPev !== undefined && !lInB && globalThis.__rt._pev_matches_slot(rPev, rPevOff, lb, lKey, lo)) return true;
  }
  if (typeof lb === "number" || typeof rb === "number") {
    let la = typeof lb === "number" ? lb : globalThis.__rt._dangling_of.get(lb);
    if (la === undefined && lb !== null && typeof lb === "object") la = globalThis.__rt._addrs.get(lb);
    let ra = typeof rb === "number" ? rb : globalThis.__rt._dangling_of.get(rb);
    if (ra === undefined && rb !== null && typeof rb === "object") ra = globalThis.__rt._addrs.get(rb);
    if (la !== undefined && ra !== undefined) {
      const lBlk = typeof lb === "object" && lb !== null ? globalThis.__rt._blk_get(lb) : undefined;
      const rBlk = typeof rb === "object" && rb !== null ? globalThis.__rt._blk_get(rb) : undefined;
      const lStep = lInB ? 1 : (lEs !== undefined ? lEs : (lBlk !== undefined ? lBlk.es : (ArrayBuffer.isView(lb) && lb.BYTES_PER_ELEMENT ? lb.BYTES_PER_ELEMENT : 1)));
      const rStep = rInB ? 1 : (rEs !== undefined ? rEs : (rBlk !== undefined ? rBlk.es : (ArrayBuffer.isView(rb) && rb.BYTES_PER_ELEMENT ? rb.BYTES_PER_ELEMENT : 1)));
      return ((la + (lo * lStep) / lFlat) >>> 0) ===
        ((ra + (ro * rStep) / rFlat) >>> 0);
    }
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
  const x = globalThis.__rt.addr(a, aSize) >>> 0;
  const y = globalThis.__rt.addr(b, bSize) >>> 0;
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
  const x = globalThis.__rt.addr(a.$m, 1) >>> 0;
  const y = globalThis.__rt.addr(b.$m, 1) >>> 0;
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
  if (p.$pr !== undefined) {
    if (count === 0) return p;
    if (globalThis.__rt._pod_elem_view_of !== null && globalThis.__rt._pod_elem_view_of.has(p.$b) && typeof p.$o === "number") {
      return { $b: p.$b, $o: p.$o + count };
    }
    throw __rt.abort_error(new Error(
      "mires: pointer arithmetic cannot leave a zero-offset aggregate field",
    ));
  }
  if (p.$s === undefined) return { $b: p.$b, $o: p.$o + count };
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
  if ((Array.isArray(buf) || ArrayBuffer.isView(buf)) && off + n > buf.length) {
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
  const bv = globalThis.__rt._bv;
  if (sSc !== undefined && dSc === undefined) {
    if (src.$o % sSc !== 0 || count % sSc !== 0) return false;
    const sBuf = bv !== null ? bv.unwrap_buf(src.$b) : src.$b;
    const dBuf = bv !== null ? bv.unwrap_buf(dst.$b) : dst.$b;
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
          if (plain || globalThis.__rt._boxes === null) own.buf[own.off] = val;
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
    const sBuf = bv !== null ? bv.unwrap_buf(src.$b) : src.$b;
    const sMap = globalThis.__rt._opaque_bytes.get(sBuf);
    if (sMap === undefined) return false;
    const n = count / dSc;
    for (let i = 0; i < n; i++) {
      const tok = sMap.get(src.$o + i * dSc);
      if (tok === undefined || tok.es !== dSc) return false;
    }
    const dBuf = bv !== null ? bv.unwrap_buf(dst.$b) : dst.$b;
    const dBase = dst.$o / dSc;
    const put = globalThis.__rt._put;
    const dIsHeap = globalThis.__rt._blk_get(dBuf) !== undefined;
    for (let i = 0; i < n; i++) {
      const tok = sMap.get(src.$o + i * dSc);
      const cl = typeof effCl === "function" ? effCl : (typeof tok.cl === "function" ? tok.cl : null);
      const v = cl !== null ? cl(tok.val) : tok.val;
      if (plain || globalThis.__rt._boxes === null) dBuf[dBase + i] = v;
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
        if (globalThis.__rt._boxes === null) own.buf[own.off] = v;
        else globalThis.__rt._put(own.buf, own.off, v, globalThis.__rt._blk_get(own.buf) !== undefined);
      }
    }
  }
};

globalThis.__rt.copy = (dst, src, count, clone, plain) => {
  if (count === 0) return;
  if (
    globalThis.__rt._w2 !== null && globalThis.__rt._w2.active &&
    ((typeof dst === "number" && (dst | 0) < 0) || (typeof src === "number" && (src | 0) < 0))
  ) {
    globalThis.__rt._w2.copy(dst, src, count, clone, plain);
    return;
  }
  if (globalThis.__rt._opaque_bytes !== null) {
    _copy_slow(dst, src, count, clone, plain);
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
  _copy_slow(dst, src, count, clone, plain);
};
function _copy_slow(dst, src, count, clone, plain) {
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
  if (globalThis.__rt._copy_window(dst, src, count, clone, plain, true)) return;
  let effCl = clone, fromNs = false;
  if (clone === undefined && globalThis.__rt._bv !== null) {
    const r = globalThis.__rt._bv.prep_copy_pair(dst, src, count);
    dst = r.dst; src = r.src; fromNs = r.fromNs; effCl = r.cl;
  }
  if (globalThis.__rt._op !== null && dst.$s !== src.$s && globalThis.__rt._opaque_copy(dst, src, count, effCl, plain)) return;
  globalThis.__rt._scales(dst, src, "copy");
  const d = globalThis.__rt._run(dst, count, "copy");
  const s = globalThis.__rt._run(src, count, "copy");
  if (!fromNs && effCl === undefined && dst.$s === undefined && src.$s === undefined) {
    if (globalThis.__rt._opaque_bytes !== null && typeof d.off === "number" && typeof s.off === "number") {
      globalThis.__rt._opaque_prop(d.buf, d.off, s.buf, s.off, s.n);
    }
    const dBlk = globalThis.__rt._blk_get(d.buf);
    if (dBlk !== undefined && dBlk.es === 1 && dBlk.fresh) dBlk.fresh = false;
  }
  if (effCl === undefined && d.buf === s.buf && (Array.isArray(d.buf) || ArrayBuffer.isView(d.buf))
      && (ArrayBuffer.isView(d.buf) || globalThis.__rt._bv === null || !globalThis.__rt._bv.is_bv(d.buf))) {
    d.buf.copyWithin(d.off, s.off, s.off + s.n);
    return;
  }
  if (effCl === undefined && ArrayBuffer.isView(d.buf) && ArrayBuffer.isView(s.buf)
      && d.buf.constructor === s.buf.constructor) {
    d.buf.set(s.buf.subarray(s.off, s.off + s.n), d.off);
    return;
  }
  const bv = globalThis.__rt._bv;
  const down = (bv !== null ? bv.unwrap_buf(d.buf) : d.buf) === (bv !== null ? bv.unwrap_buf(s.buf) : s.buf) && d.off > s.off;
  if (typeof d.off === "string" || typeof s.off === "string") {
    if (s.n === 0) return;
    const sv = typeof s.off === "string" && !Object.prototype.hasOwnProperty.call(s.buf, s.off) ? undefined : s.buf[s.off];
    if (effCl === undefined && (fromNs || globalThis.__rt._rebinds(dst, d.buf, s))) {
      globalThis.__rt._set_prop(d.buf, d.off, sv);
      return;
    }
    const each = typeof effCl === "function" ? (fromNs ? (v) => (v === null || typeof v !== "object" ? v : effCl(v)) : effCl) : (v) => v;
    if (plain || globalThis.__rt._boxes === null) {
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
  if (plain || globalThis.__rt._boxes === null) {
    if (down) { for (let i = s.n - 1; i >= 0; i--) d.buf[d.off + i] = each(s.buf[s.off + i]); }
    else { for (let i = 0; i < s.n; i++) d.buf[d.off + i] = each(s.buf[s.off + i]); }
    return;
  }
  const put = globalThis.__rt._put;
  const dIsHeap = globalThis.__rt._blk_get(d.buf) !== undefined;
  if (down) { for (let i = s.n - 1; i >= 0; i--) put(d.buf, d.off + i, each(s.buf[s.off + i]), dIsHeap); }
  else { for (let i = 0; i < s.n; i++) put(d.buf, d.off + i, each(s.buf[s.off + i]), dIsHeap); }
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
      if (old !== value) globalThis.__rt.overwrite(old, value);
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
      if (old !== value) globalThis.__rt.overwrite(old, value);
      value = old;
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
    if (old !== value) globalThis.__rt.overwrite(old, value);
    value = old;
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
globalThis.__rt.copy_nonoverlapping = (dst, src, count, clone, plain) => {
  if (count === 0) return;
  if (
    globalThis.__rt._w2 !== null && globalThis.__rt._w2.active &&
    ((typeof dst === "number" && (dst | 0) < 0) || (typeof src === "number" && (src | 0) < 0))
  ) {
    globalThis.__rt._w2.copy(dst, src, count, clone, plain);
    return;
  }
  if (globalThis.__rt._opaque_bytes !== null) {
    _copy_no_slow(dst, src, count, clone, plain);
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
  _copy_no_slow(dst, src, count, clone, plain);
};
function _copy_no_slow(dst, src, count, clone, plain) {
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
  if (globalThis.__rt._copy_window(dst, src, count, clone, plain, false)) return;
  if (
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
        (soff === 0 && sb.length === 1 && (globalThis.__rt._boxed.has(sb) || (sb[0] !== null && typeof sb[0] === "object")))
      ) {
        globalThis.__rt._set_prop(db, doff, sb[soff]);
        return;
      }
    }
  }
  let effCl = clone, fromNs = false;
  if (clone === undefined && globalThis.__rt._bv !== null) {
    const r = globalThis.__rt._bv.prep_copy_pair(dst, src, count);
    dst = r.dst; src = r.src; fromNs = r.fromNs; effCl = r.cl;
  }
  if (globalThis.__rt._op !== null && dst.$s !== src.$s && globalThis.__rt._opaque_copy(dst, src, count, effCl, plain)) return;
  globalThis.__rt._scales(dst, src, "copy_nonoverlapping");
  const d = globalThis.__rt._run(dst, count, "copy_nonoverlapping");
  const s = globalThis.__rt._run(src, count, "copy_nonoverlapping");
  if (!fromNs && effCl === undefined && dst.$s === undefined && src.$s === undefined) {
    if (globalThis.__rt._opaque_bytes !== null && typeof d.off === "number" && typeof s.off === "number") {
      globalThis.__rt._opaque_prop(d.buf, d.off, s.buf, s.off, s.n);
    }
    const dBlk = globalThis.__rt._blk_get(d.buf);
    if (dBlk !== undefined && dBlk.es === 1 && dBlk.fresh) dBlk.fresh = false;
  }
  if (effCl === undefined && ArrayBuffer.isView(d.buf) && ArrayBuffer.isView(s.buf)
      && d.buf.constructor === s.buf.constructor) {
    d.buf.set(s.buf.subarray(s.off, s.off + s.n), d.off);
    return;
  }
  if (typeof d.off === "string" || typeof s.off === "string") {
    if (s.n === 0) return;
    const sv = typeof s.off === "string" && !Object.prototype.hasOwnProperty.call(s.buf, s.off) ? undefined : s.buf[s.off];
    if (effCl === undefined && (fromNs || globalThis.__rt._rebinds(dst, d.buf, s))) {
      globalThis.__rt._set_prop(d.buf, d.off, sv);
      return;
    }
    const each = typeof effCl === "function" ? (fromNs ? (v) => (v === null || typeof v !== "object" ? v : effCl(v)) : effCl) : (v) => v;
    if (plain || globalThis.__rt._boxes === null) {
      globalThis.__rt._set_prop(d.buf, d.off, each(sv));
      return;
    }
    globalThis.__rt._put(d.buf, d.off, each(sv), globalThis.__rt._blk_get(d.buf) !== undefined);
    return;
  }
  if (effCl === undefined && (fromNs || globalThis.__rt._rebinds(dst, d.buf, s))) {
    for (let i = 0; i < s.n; i++) d.buf[d.off + i] = s.buf[s.off + i];
    return;
  }
  const each = typeof effCl === "function" ? (fromNs ? (v) => (v === null || typeof v !== "object" ? v : effCl(v)) : effCl) : (v) => v;
  if (plain || globalThis.__rt._boxes === null) {
    for (let i = 0; i < s.n; i++) d.buf[d.off + i] = each(s.buf[s.off + i]);
    return;
  }
  const put = globalThis.__rt._put;
  const dIsHeap = globalThis.__rt._blk_get(d.buf) !== undefined;
  for (let i = 0; i < s.n; i++) put(d.buf, d.off + i, each(s.buf[s.off + i]), dIsHeap);
}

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
  const bv = globalThis.__rt._bv;
  const dRaw = bv !== null ? bv.unwrap_buf(dst.$b) : dst.$b;
  const sRaw = bv !== null ? bv.unwrap_buf(src.$b) : src.$b;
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
globalThis.__rt.write_bytes = (dst, byte, count, zero) => {
  if (count === 0) return;
  if (globalThis.__rt._w2 !== null && globalThis.__rt._w2.active && typeof dst === "number" && (dst | 0) < 0) {
    globalThis.__rt._w2.fill(dst, byte, count);
    return;
  }
  if (typeof dst === "number" && globalThis.__rt._live_addrs !== null && dst >= 4096) {
    dst = globalThis.__rt.resolve_addr(dst, zero === undefined ? 1 : undefined);
  }
  let value = byte;
  if (zero !== undefined) {
    if (byte !== 0) {
      throw __rt.abort_error(new Error(
        "mires: `write_bytes` of the byte " + byte +
          " over a pointee that is wider than a byte (only zero has a value there)",
      ));
    }
    value = zero;
  }
  if (typeof dst === "object" && dst !== null && dst.$w !== undefined) {
    const w = dst.$w;
    if (w === 0) return;
    if (dst.$b !== null && typeof dst.$b === "object") {
      const blk = globalThis.__rt._blk_get(dst.$b);
      if (blk !== undefined && blk.es === 1 && blk.fresh) blk.fresh = false;
    }
    if (Array.isArray(value) || ArrayBuffer.isView(value)) {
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
    if (d.n > 0) globalThis.__rt._set_prop(d.buf, d.off, value);
    return;
  }
  _write_bytes_fill(d.buf, d.off, d.n, value);
};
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
function _write_bytes_fill(buf, off, n, value) {
  if (value === null || typeof value !== "object") {
    if (Array.isArray(buf) || (ArrayBuffer.isView(buf) && !(buf instanceof DataView))) {
      buf.fill(value, off, off + n);
    } else {
      for (let i = 0; i < n; i++) buf[off + i] = value;
    }
    return;
  }
  if (ArrayBuffer.isView(value)) {
    for (let i = 0; i < n; i++) buf[off + i] = value.slice();
    return;
  }
  for (let i = 0; i < n; i++) buf[off + i] = _write_bytes_clone(value);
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
      if (noff % s === 0) {
        if (ur.isBv && globalThis.__rt._bv !== null) {
          const baseBuf = globalThis.__rt._bv.unwrap_buf(ur.buf);
          return { $b: baseBuf, $o: noff / s };
        }
        return { $b: ur.buf, $o: noff / s };
      }
      return {
        $b: globalThis.__rt._unscale_refuse_view(
          ur.buf,
          noff,
          s,
          ur.origScale,
          ur.isBv,
          "mires: byte offset " + noff + " is not a multiple of " + s + ", so it does not name an element",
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


