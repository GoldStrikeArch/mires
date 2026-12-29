import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import "../runtime/shim.js";

const rt = globalThis.__rt;

function cmpVal(a, b, cmp) {
  if (cmp === null) return a < b ? -1 : a > b ? 1 : 0;
  return cmp === 1 ? rt.utf8_cmp_utf16(a, b) : cmp(a, b);
}

function verifyBTree(m, cmp, isSet) {
  let count = 0;
  let leafDepth = -1;
  let prevKey;
  let hasPrev = false;

  function walk(node, depth, isRoot) {
    assert.ok(Array.isArray(node.k), "node.k must be an Array");
    if (isSet) {
      assert.equal(node.v, null, "set node.v must be null");
    } else {
      assert.ok(Array.isArray(node.v), "map node.v must be an Array");
      assert.equal(node.v.length, node.k.length, "node.v.length must match node.k.length");
    }
    if (isRoot) {
      assert.ok(node.k.length <= 32, `root key count ${node.k.length} > 32`);
      if (node.c !== null) {
        assert.ok(node.k.length >= 1, "internal root must have >= 1 key");
      }
    } else {
      assert.ok(
        node.k.length >= 15 && node.k.length <= 32,
        `non-root key count ${node.k.length} out of [15, 32]`,
      );
    }
    if (node.c === null) {
      if (leafDepth === -1) leafDepth = depth;
      else assert.equal(depth, leafDepth, "all leaves must have identical depth");
      for (let i = 0; i < node.k.length; i++) {
        const k = node.k[i];
        if (hasPrev) {
          assert.ok(cmpVal(prevKey, k, cmp) < 0, `keys out of order: ${prevKey} >= ${k}`);
        }
        prevKey = k;
        hasPrev = true;
        count++;
      }
    } else {
      assert.equal(node.c.length, node.k.length + 1, "internal c.length must be k.length + 1");
      for (let i = 0; i < node.k.length; i++) {
        walk(node.c[i], depth + 1, false);
        const k = node.k[i];
        if (hasPrev) {
          assert.ok(cmpVal(prevKey, k, cmp) < 0, `keys out of order: ${prevKey} >= ${k}`);
        }
        prevKey = k;
        hasPrev = true;
        count++;
      }
      walk(node.c[node.k.length], depth + 1, false);
    }
  }

  walk(m.r, 0, true);
  assert.equal(count, m.size, `tree key count ${count} !== m.size ${m.size}`);
  return leafDepth;
}

function collectIter(m) {
  const it = rt.bt_iter(m);
  const out = [];
  let expectedRem = m.size;
  while (rt.bt_next(it)) {
    const n = rt._bt_r[0];
    const i = rt._bt_r[1];
    out.push([n.k[i], n.v !== null ? n.v[i] : undefined]);
    expectedRem--;
    assert.equal(it.rem, expectedRem);
  }
  assert.equal(it.rem, 0);
  assert.equal(rt.bt_next(it), false);
  assert.equal(rt.bt_next_back(it), false);
  return out;
}

function collectIterBack(m) {
  const it = rt.bt_iter(m);
  const out = [];
  while (rt.bt_next_back(it)) {
    const n = rt._bt_r[0];
    const i = rt._bt_r[1];
    out.push([n.k[i], n.v !== null ? n.v[i] : undefined]);
  }
  assert.equal(it.rem, 0);
  assert.equal(rt.bt_next(it), false);
  assert.equal(rt.bt_next_back(it), false);
  return out;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0);
  };
}

test("Hybrid B-Tree sizes 0, 1, 16, 31, 32, 33, 100, 1000, 5000: inserts, overwrites, deletes, invariants", () => {
  for (const n of [0, 1, 16, 31, 32, 33, 100, 1000, 5000]) {
    const m = rt.bt_new(false);
    const rng = mulberry32(0x12345678 ^ n);
    const keys = [];
    for (let i = 0; i < n; i++) keys.push(i);
    // Deterministic Fisher-Yates shuffle
    for (let i = n - 1; i > 0; i--) {
      const j = rng() % (i + 1);
      const tmp = keys[i];
      keys[i] = keys[j];
      keys[j] = tmp;
    }

    for (let i = 0; i < n; i++) {
      const k = keys[i];
      const existed = rt.bt_set(m, k, k * 10 + 1, null);
      assert.equal(existed, false);
      // Verify _bt_r[0]/[1] tracks exact inserted slot even across splits
      assert.equal(rt._bt_r[0].k[rt._bt_r[1]], k);
      assert.equal(rt._bt_r[0].v[rt._bt_r[1]], k * 10 + 1);
    }
    assert.equal(m.size, n);
    const depth = verifyBTree(m, null, false);
    if (n <= 32) {
      assert.equal(depth, 0, `size ${n} <= 32 must stay single flat leaf`);
      assert.equal(m.r.c, null);
    } else {
      assert.ok(depth >= 1, `size ${n} > 32 must split into B-Tree`);
    }

    // Lookup, overwrite, and first/last verification
    for (let i = 0; i < n; i++) {
      assert.equal(rt.bt_has(m, i, null), true);
      assert.equal(rt.bt_get(m, i, null), i * 10 + 1);
      assert.equal(rt.bt_find(m, i, null), true);
      assert.equal(rt._bt_r[0].v[rt._bt_r[1]], i * 10 + 1);
      // Overwrite
      assert.equal(rt.bt_set(m, i, i * 10 + 2, null), true);
      assert.equal(rt._bt_r[2], i * 10 + 1);
      assert.equal(rt._bt_r[0].v[rt._bt_r[1]], i * 10 + 2);
    }
    assert.equal(rt.bt_has(m, -1, null), false);
    assert.equal(rt.bt_has(m, n, null), false);
    assert.equal(rt.bt_get(m, n, null), undefined);
    assert.equal(rt.bt_find(m, n, null), false);

    if (n === 0) {
      assert.equal(rt.bt_first(m), false);
      assert.equal(rt.bt_last(m), false);
    } else {
      assert.equal(rt.bt_first(m), true);
      assert.equal(rt._bt_r[0].k[rt._bt_r[1]], 0);
      assert.equal(rt.bt_last(m), true);
      assert.equal(rt._bt_r[0].k[rt._bt_r[1]], n - 1);
    }

    // Ordered forward and reverse iteration
    const fwd = collectIter(m);
    assert.equal(fwd.length, n);
    for (let i = 0; i < n; i++) {
      assert.equal(fwd[i][0], i);
      assert.equal(fwd[i][1], i * 10 + 2);
    }
    const rev = collectIterBack(m);
    assert.equal(rev.length, n);
    for (let i = 0; i < n; i++) {
      assert.equal(rev[i][0], n - 1 - i);
      assert.equal(rev[i][1], (n - 1 - i) * 10 + 2);
    }

    // Delete half in reverse order, verify invariants, delete rest randomly
    for (let i = n - 1; i >= (n >> 1); i--) {
      assert.equal(rt.bt_del(m, i, null), true);
      assert.equal(rt._bt_r[3], i);
      assert.equal(rt._bt_r[2], i * 10 + 2);
      assert.equal(rt.bt_del(m, i, null), false);
    }
    verifyBTree(m, null, false);
    assert.equal(m.size, n >> 1);

    // Delete remaining in shuffled order
    const rem = [];
    for (let i = 0; i < (n >> 1); i++) rem.push(i);
    for (let i = rem.length - 1; i > 0; i--) {
      const j = rng() % (i + 1);
      const tmp = rem[i];
      rem[i] = rem[j];
      rem[j] = tmp;
    }
    for (const k of rem) {
      assert.equal(rt.bt_del(m, k, null), true);
      assert.equal(rt._bt_r[3], k);
    }
    assert.equal(m.size, 0);
    verifyBTree(m, null, false);
  }
});

test("Hybrid B-Tree pop_first, pop_last, and double-ended iterator meeting in middle", () => {
  for (const n of [0, 1, 2, 31, 32, 33, 250, 1200]) {
    const m = rt.bt_new(false);
    for (let i = 0; i < n; i++) {
      rt.bt_set(m, i * 2, i, null);
    }
    verifyBTree(m, null, false);

    // Test double-ended meeting in the middle with various front/back patterns
    const it = rt.bt_iter(m);
    const cloned = rt.bt_iter_clone(it);
    const front = [];
    const back = [];
    let toggle = 0;
    while (true) {
      if ((toggle++ % 3) !== 0) {
        if (!rt.bt_next(it)) break;
        front.push(rt._bt_r[0].k[rt._bt_r[1]]);
      } else {
        if (!rt.bt_next_back(it)) break;
        back.push(rt._bt_r[0].k[rt._bt_r[1]]);
      }
    }
    assert.equal(rt.bt_next(it), false);
    assert.equal(rt.bt_next_back(it), false);
    assert.equal(it.rem, 0);
    const combined = front.concat(back.reverse());
    assert.equal(combined.length, n);
    for (let i = 0; i < n; i++) assert.equal(combined[i], i * 2);

    // Cloned cursor is untouched and still yields all n elements
    assert.equal(cloned.rem, n);
    let cCount = 0;
    while (rt.bt_next(cloned)) cCount++;
    assert.equal(cCount, n);

    // Alternating pop_first and pop_last drains the whole B-Tree cleanly
    let lo = 0;
    let hi = n - 1;
    let step = 0;
    while (m.size > 0) {
      if ((step++ & 1) === 0) {
        assert.equal(rt.bt_pop_first(m), true);
        assert.equal(rt._bt_r[3], lo * 2);
        assert.equal(rt._bt_r[2], lo);
        lo++;
      } else {
        assert.equal(rt.bt_pop_last(m), true);
        assert.equal(rt._bt_r[3], hi * 2);
        assert.equal(rt._bt_r[2], hi);
        hi--;
      }
      if (m.size % 50 === 0) verifyBTree(m, null, false);
    }
    assert.equal(lo, hi + 1);
    assert.equal(rt.bt_pop_first(m), false);
    assert.equal(rt.bt_pop_last(m), false);
    verifyBTree(m, null, false);
  }
});

test("Hybrid B-Tree bt_range: Included/Excluded/Unbounded, double-ended, and invalid-bound panics", () => {
  for (const n of [0, 10, 32, 33, 500]) {
    const m = rt.bt_new(false);
    // Insert even integers 0, 2, 4, ..., 2*(n-1)
    for (let i = 0; i < n; i++) rt.bt_set(m, i * 2, i, null);

    const checkRange = (lo, loKind, hi, hiKind) => {
      const expected = [];
      for (let i = 0; i < n; i++) {
        const k = i * 2;
        const okLo = loKind === 0 || (loKind === 1 ? k >= lo : k > lo);
        const okHi = hiKind === 0 || (hiKind === 1 ? k <= hi : k < hi);
        if (okLo && okHi) expected.push(k);
      }

      // Forward check (also verify `rem` size_hint contract: either -1 or exact count)
      const itF = rt.bt_range(m, lo, loKind, hi, hiKind, null);
      assert.ok(
        itF.rem === -1 || itF.rem === expected.length,
        `rem=${itF.rem} expected=${expected.length} n=${n} (${loKind}:${lo}..${hiKind}:${hi})`,
      );
      const exactRem = itF.rem >= 0;
      let expectedRem = itF.rem;
      const gotF = [];
      while (rt.bt_next(itF)) {
        gotF.push(rt._bt_r[0].k[rt._bt_r[1]]);
        if (exactRem) {
          expectedRem--;
          assert.equal(itF.rem, expectedRem);
        }
      }
      assert.deepEqual(gotF, expected, `fwd n=${n} (${loKind}:${lo}..${hiKind}:${hi})`);
      if (exactRem) assert.equal(itF.rem, 0);

      // Reverse check
      const itB = rt.bt_range(m, lo, loKind, hi, hiKind, null);
      const gotB = [];
      while (rt.bt_next_back(itB)) gotB.push(rt._bt_r[0].k[rt._bt_r[1]]);
      assert.deepEqual(gotB.reverse(), expected, `rev n=${n} (${loKind}:${lo}..${hiKind}:${hi})`);

      // Meet-in-middle check
      const itM = rt.bt_range(m, lo, loKind, hi, hiKind, null);
      const mf = [];
      const mb = [];
      let t = 0;
      while (true) {
        if ((t++ & 1) === 0) {
          if (!rt.bt_next(itM)) break;
          mf.push(rt._bt_r[0].k[rt._bt_r[1]]);
        } else {
          if (!rt.bt_next_back(itM)) break;
          mb.push(rt._bt_r[0].k[rt._bt_r[1]]);
        }
      }
      assert.deepEqual(mf.concat(mb.reverse()), expected);
    };

    const probes = [-2, 0, 1, 2, 30, 31, 32, 64, 65, 200, 998, 1000];
    checkRange(0, 0, 0, 0);
    for (const p of probes) {
      checkRange(p, 1, 0, 0);
      checkRange(p, 2, 0, 0);
      checkRange(0, 0, p, 1);
      checkRange(0, 0, p, 2);
      checkRange(p, 1, p, 1);
      checkRange(p, 1, p, 2);
      checkRange(p, 2, p, 1);
      checkRange(p, 1, p + 1, 1);
      checkRange(p, 2, p + 1, 2);
      checkRange(p, 1, p + 66, 2);
      checkRange(p, 2, p + 66, 1);
    }
  }

  // Invalid bounds must throw/abort even on an empty map
  const empty = rt.bt_new(false);
  assert.throws(() => rt.bt_range(empty, 5, 1, 1, 2, null));
  assert.throws(() => rt.bt_range(empty, 5, 1, 1, 1, null));
  assert.throws(() => rt.bt_range(empty, 5, 2, 5, 2, null));
});

test("Hybrid B-Tree bt_range rem size_hint never undercounts across internal-node separators", () => {
  const m = rt.bt_new(false);
  for (let i = 0; i < 100; i++) rt.bt_set(m, i, i, null);
  assert.ok(m.r.c !== null && m.r.k.length >= 3, "expected multi-separator internal root");
  const sep0 = m.r.k[0];
  const sep2 = m.r.k[2];

  // Spanning multiple separators in the same internal node must return unknown length (-1),
  // never the separator index span (`bi[0] - fi[0] + 1`).
  const itSpan = rt.bt_range(m, sep0, 1, sep2, 1, null);
  assert.equal(itSpan.rem, -1);
  let count = 0;
  while (rt.bt_next(itSpan)) count++;
  assert.equal(count, sep2 - sep0 + 1);
  assert.ok(count > 3);

  // Single-element range landing on one internal separator still has exact rem === 1.
  const itSingle = rt.bt_range(m, sep0, 1, sep0, 1, null);
  assert.equal(itSingle.rem, 1);
  assert.equal(rt.bt_next(itSingle), true);
  assert.equal(rt._bt_r[0].k[rt._bt_r[1]], sep0);
  assert.equal(itSingle.rem, 0);
  assert.equal(rt.bt_next(itSingle), false);

  // Single-leaf B-tree range still computes exact rem === bi[0] - fi[0] + 1.
  const small = rt.bt_new(false);
  for (let i = 0; i < 20; i++) rt.bt_set(small, i, i, null);
  assert.equal(small.r.c, null);
  const itLeaf = rt.bt_range(small, 4, 1, 12, 1, null);
  assert.equal(itLeaf.rem, 9);
  let leafCount = 0;
  while (rt.bt_next(itLeaf)) leafCount++;
  assert.equal(leafCount, 9);
  assert.equal(itLeaf.rem, 0);
});

test("Hybrid B-Tree comparators: UTF-16 Rust UTF-8 order (cmp=1), BigInt, custom cmp, preserve_key", () => {
  // 1. UTF-16 strings with U+E000 vs U+10000: in UTF-8, U+E000 (0xEE) < U+10000 (0xF0)
  const sm = rt.bt_new(false);
  const u10000 = String.fromCodePoint(0x10000);
  const ue000 = "\uE000";
  const uffff = "\uFFFF";
  const inputs = [u10000, "z", ue000, "a", uffff, "", "\u007f", "\u0080", "\uD7FF"];
  for (let i = 0; i < inputs.length; i++) {
    rt.bt_set(sm, inputs[i], i, 1);
  }
  verifyBTree(sm, 1, false);
  const orderedKeys = collectIter(sm).map(([k]) => k);
  assert.deepEqual(orderedKeys, ["", "a", "z", "\u007f", "\u0080", "\uD7FF", ue000, uffff, u10000]);

  // 2. BigInt keys (i64/u64) with cmp === null
  const bm = rt.bt_new(false);
  const bigs = [
    BigInt("9223372036854775807"),
    BigInt("-9223372036854775808"),
    BigInt("0"),
    BigInt("-1"),
    BigInt("1"),
  ];
  for (let i = 0; i < bigs.length; i++) rt.bt_set(bm, bigs[i], i, null);
  verifyBTree(bm, null, false);
  assert.deepEqual(
    collectIter(bm).map(([k]) => k),
    [
      BigInt("-9223372036854775808"),
      BigInt("-1"),
      BigInt("0"),
      BigInt("1"),
      BigInt("9223372036854775807"),
    ],
  );

  // 3. Custom comparator (reverse numeric order) over > 32 keys
  const revCmp = (a, b) => (a > b ? -1 : a < b ? 1 : 0);
  const cm = rt.bt_new(false);
  for (let i = 0; i < 80; i++) rt.bt_set(cm, i, i * 3, revCmp);
  verifyBTree(cm, revCmp, false);
  const revOut = collectIter(cm).map(([k]) => k);
  assert.equal(revOut[0], 79);
  assert.equal(revOut[79], 0);

  // 4. preserve_key (5th arg ok): overwriting preserves original String object
  const pkm = rt.bt_new(false);
  const orig = { s: "alpha", cap: 64 };
  const dup = { s: "alpha", cap: 5 };
  assert.equal(rt.bt_set(pkm, orig.s, 100, null, orig), false);
  assert.equal(rt.bt_set(pkm, dup.s, 200, null, dup), true);
  assert.equal(rt._bt_r[2], 100);
  assert.equal(rt.bt_find(pkm, "alpha", null), true);
  const pair = rt._bt_r[0].v[rt._bt_r[1]];
  assert.equal(pair[0], 200);
  assert.strictEqual(pair[1], orig);
  assert.equal(pair[1].cap, 64);
});

test("Hybrid B-Tree __proto__/constructor keys and polluted Object.prototype safety", () => {
  const polluted = ["c", "v", "k", "r", "size", "fn", "fi", "bn", "bi", "rem"];
  for (const prop of polluted) {
    Object.defineProperty(Object.prototype, prop, {
      value: "POLLUTED",
      configurable: true,
      writable: true,
    });
  }
  try {
    const m = rt.bt_new(false);
    const special = [
      "__proto__",
      "constructor",
      "toString",
      "valueOf",
      "hasOwnProperty",
      "prototype",
      "__defineGetter__",
    ];
    for (let i = 0; i < 50; i++) special.push("k_" + String(i).padStart(2, "0"));
    for (let i = 0; i < special.length; i++) {
      assert.equal(rt.bt_set(m, special[i], i, null), false);
    }
    verifyBTree(m, null, false);
    for (let i = 0; i < special.length; i++) {
      assert.equal(rt.bt_has(m, special[i], null), true);
      assert.equal(rt.bt_get(m, special[i], null), i);
    }
    const sorted = special.slice().sort();
    assert.deepEqual(
      collectIter(m).map(([k]) => k),
      sorted,
    );
    assert.equal(rt.bt_del(m, "__proto__", null), true);
    assert.equal(rt.bt_has(m, "__proto__", null), false);
    verifyBTree(m, null, false);
  } finally {
    for (const prop of polluted) {
      delete Object.prototype[prop];
    }
  }
});

test("Hybrid B-Tree set mode (v === null), bt_clone, and unwind-safe sorted drop order", () => {
  // Set mode across splits and merges
  const s = rt.bt_new(true);
  for (let i = 0; i < 120; i++) {
    assert.equal(rt.bt_set(s, i, undefined, null), false);
  }
  assert.equal(rt.bt_set(s, 50, undefined, null), true);
  verifyBTree(s, null, true);
  const sc = rt.bt_clone(s, null, null);
  verifyBTree(sc, null, true);
  assert.equal(rt.bt_del(s, 50, null), true);
  assert.equal(rt.bt_has(sc, 50, null), true);

  // Drop order in bt_clear: strictly ascending key order
  const m = rt.bt_new(false);
  for (let i = 60; i >= 1; i--) rt.bt_set(m, i, i * 10, null);
  const dropped = [];
  rt.bt_clear(m, null, (v) => dropped.push(v));
  assert.equal(m.size, 0);
  assert.equal(m.r.k.length, 0);
  assert.equal(dropped.length, 60);
  for (let i = 0; i < 60; i++) assert.equal(dropped[i], (i + 1) * 10);

  // Unwind safety: single panic drops ALL remaining entries in ascending order and rethrows
  const m2 = rt.bt_new(false);
  for (let i = 1; i <= 50; i++) rt.bt_set(m2, i, i, null);
  const seen = [];
  const boom = new Error("drop panic");
  let caught = null;
  try {
    rt.bt_clear(m2, null, (v) => {
      seen.push(v);
      if (v === 20) throw boom;
    });
  } catch (e) {
    caught = e;
  }
  assert.strictEqual(caught, boom);
  assert.equal(m2.size, 0);
  assert.equal(seen.length, 50);
  for (let i = 0; i < 50; i++) assert.equal(seen[i], i + 1);

  // Double-panic aborts with is_abort(err) === true
  const m3 = rt.bt_new(false);
  for (let i = 1; i <= 10; i++) rt.bt_set(m3, i, i, null);
  let abortErr = null;
  try {
    rt.bt_clear(m3, null, (v) => {
      if (v === 3 || v === 7) throw new Error("boom " + v);
    });
  } catch (e) {
    abortErr = e;
  }
  assert.ok(abortErr !== null);
  assert.equal(rt.is_abort(abortErr), true);

  // Partial IntoIter drop only drops remaining unyielded entries in ascending order
  const m4 = rt.bt_new(false);
  for (let i = 1; i <= 40; i++) rt.bt_set(m4, i, i, null);
  const it4 = rt.bt_iter(m4);
  assert.equal(rt.bt_next(it4), true); // yields 1
  assert.equal(rt.bt_next(it4), true); // yields 2
  assert.equal(rt.bt_next_back(it4), true); // yields 40
  const remDropped = [];
  rt.bt_iter_drop(it4, null, (v) => remDropped.push(v));
  assert.equal(remDropped.length, 37);
  assert.equal(remDropped[0], 3);
  assert.equal(remDropped[36], 39);

  // Clone with value mapper preserves ascending order & independence
  const m5 = rt.bt_new(false);
  for (let i = 40; i >= 1; i--) rt.bt_set(m5, i, { x: i }, null);
  const cloneOrder = [];
  const c5 = rt.bt_clone(m5, null, (v) => {
    cloneOrder.push(v.x);
    return { x: v.x * 2 };
  });
  assert.equal(cloneOrder.length, 40);
  for (let i = 0; i < 40; i++) assert.equal(cloneOrder[i], i + 1);
  assert.equal(rt.bt_get(m5, 10, null).x, 10);
  assert.equal(rt.bt_get(c5, 10, null).x, 20);
});

test("Hybrid B-Tree beats Map + sort() on ordered iteration and first()", () => {
  const N = 1000;
  const bt = rt.bt_new(false);
  const jm = new Map();
  for (let i = 0; i < N; i++) {
    const k = (i * 2654435761) >>> 0;
    rt.bt_set(bt, k, i, null);
    jm.set(k, i);
  }

  // Warmup
  for (let r = 0; r < 20; r++) {
    const it = rt.bt_iter(bt);
    let s = 0;
    while (rt.bt_next(it)) s += rt._bt_r[0].v[rt._bt_r[1]];
    assert.ok(s >= 0);
  }

  const ITERS = 200;
  const t0 = performance.now();
  let sumBt = 0;
  for (let r = 0; r < ITERS; r++) {
    const it = rt.bt_iter(bt);
    while (rt.bt_next(it)) sumBt += rt._bt_r[0].v[rt._bt_r[1]];
  }
  const btMs = performance.now() - t0;

  const t1 = performance.now();
  let sumMap = 0;
  for (let r = 0; r < ITERS; r++) {
    const arr = Array.from(jm);
    arr.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
    for (let i = 0; i < arr.length; i++) sumMap += arr[i][1];
  }
  const mapSortMs = performance.now() - t1;

  assert.equal(sumBt, sumMap);
  assert.ok(
    btMs < mapSortMs,
    `expected Hybrid B-Tree ordered iter (${btMs.toFixed(2)}ms) < Map+sort (${mapSortMs.toFixed(2)}ms)`,
  );
});

test("runtime/shim.js parses strictly as ES2018", async () => {
  const acorn = await import("acorn");
  const here = path.dirname(fileURLToPath(import.meta.url));
  const shimPath = path.resolve(here, "..", "runtime", "shim.js");
  const source = readFileSync(shimPath, "utf8");
  assert.doesNotThrow(() => {
    acorn.parse(source, { ecmaVersion: 2018, sourceType: "script" });
  });
});
