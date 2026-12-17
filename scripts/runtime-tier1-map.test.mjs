import assert from "node:assert/strict";
import test from "node:test";

import "../runtime/shim.js";

const rt = globalThis.__rt;

test("Tier-1 u32/u32 table: insert, update, delete, tombstone reuse, grow, clear, clone, iterate", () => {
  // key kind 0 = Uint32Array, val kind 4 = Uint32Array
  const m = rt.t1_new(0, 4, 0);
  assert.equal(m.size, 0);
  assert.equal(rt.t1_find_u32(m, 42), -1);
  assert.equal(rt.t1_del_u32(m, 42), -1);

  const N = 500;
  for (let i = 0; i < N; i++) {
    const k = (i * 2654435761) >>> 0;
    const s = rt.t1_put_u32(m, k, 4);
    assert.ok(s < 0, `expected fresh slot for key ${k}, got ${s}`);
    m.v[~s] = i * 7 + 3;
  }
  assert.equal(m.size, N);

  // Verify lookups and updates
  for (let i = 0; i < N; i++) {
    const k = (i * 2654435761) >>> 0;
    const s = rt.t1_find_u32(m, k);
    assert.ok(s >= 0, `missing key ${k}`);
    assert.equal(m.v[s], i * 7 + 3);
    const s2 = rt.t1_put_u32(m, k, 4);
    assert.equal(s2, s, "updating existing key must return positive slot");
    m.v[s2] = i * 11 + 1;
  }
  assert.equal(m.size, N);

  // Clone preserves exact entries independently
  const cloned = rt.t1_clone(m, 0, 4);
  assert.equal(cloned.size, N);

  // Delete evens to create tombstones, then reinsert new keys to exercise tombstone reuse & rehash
  for (let i = 0; i < N; i += 2) {
    const k = (i * 2654435761) >>> 0;
    const d = rt.t1_del_u32(m, k);
    assert.ok(d >= 0);
    assert.equal(m.v[d], i * 11 + 1);
    assert.equal(rt.t1_find_u32(m, k), -1);
    assert.equal(rt.t1_del_u32(m, k), -1);
  }
  assert.equal(m.size, N / 2);

  // Cloned copy must be unaffected by mutations on original
  for (let i = 0; i < N; i++) {
    const k = (i * 2654435761) >>> 0;
    const s = rt.t1_find_u32(cloned, k);
    assert.ok(s >= 0);
    assert.equal(cloned.v[s], i * 11 + 1);
  }

  // Reinsert fresh keys across tombstone churn
  for (let i = 0; i < 600; i++) {
    const k = (0x8000_0000 + i) >>> 0;
    const s = rt.t1_put_u32(m, k, 4);
    assert.ok(s < 0);
    m.v[~s] = i;
  }
  assert.equal(m.size, N / 2 + 600);

  // Iterate via t1_next_slot and verify exact element count and contents
  const seen = new Map();
  let idx = rt.t1_next_slot(m, 0);
  while (idx >= 0) {
    seen.set(m.k[idx], m.v[idx]);
    idx = rt.t1_next_slot(m, idx + 1);
  }
  assert.equal(seen.size, m.size);
  for (let i = 1; i < N; i += 2) {
    const k = (i * 2654435761) >>> 0;
    assert.equal(seen.get(k), i * 11 + 1);
  }
  for (let i = 0; i < 600; i++) {
    assert.equal(seen.get((0x8000_0000 + i) >>> 0), i);
  }

  // Clear resets size and tombstones
  rt.t1_clear(m, false);
  assert.equal(m.size, 0);
  assert.equal(m.tomb, 0);
  assert.equal(rt.t1_next_slot(m, 0), -1);
});

test("Tier-1 i32/JsArray table: negative keys, reserve, cloneVal, and JsArray clear", () => {
  // key kind 1 = Int32Array, val kind 8 = JS Array
  const m = rt.t1_new(1, 8, 16);
  const keys = [-2147483648, -1, 0, 1, 2147483647, -123456, 987654];
  for (const k of keys) {
    const s = rt.t1_put_i32(m, k, 8);
    assert.ok(s < 0);
    m.v[~s] = { s: `v:${k}`, cap: 8 };
  }
  assert.equal(m.size, keys.length);

  rt.t1_reserve(m, 1, 8, 100);
  assert.ok(m.c.length >= 128);
  for (const k of keys) {
    const s = rt.t1_find_i32(m, k);
    assert.ok(s >= 0);
    assert.equal(m.v[s].s, `v:${k}`);
  }

  const c = rt.t1_clone(m, 1, 8, (v) => ({ s: v.s, cap: v.s.length }));
  assert.equal(c.size, keys.length);
  for (const k of keys) {
    const s = rt.t1_find_i32(c, k);
    assert.ok(s >= 0);
    assert.equal(c.v[s].s, `v:${k}`);
    assert.notEqual(c.v[s], m.v[rt.t1_find_i32(m, k)]);
  }

  rt.t1_clear(m, true);
  assert.equal(m.size, 0);
  for (let i = 0; i < m.v.length; i++) {
    assert.equal(m.v[i], undefined);
  }
});

test("Tier-1 f64 48-bit packed (usize, u16) keys and set mode (val kind -1)", () => {
  // key kind 2 = Float64Array, val kind 4 = Uint32Array
  const m = rt.t1_new(2, 4, 0);
  const pairs = [
    [0, 0],
    [0, 65535],
    [1, 0],
    [1, 65535],
    [0x12345678, 0xabcd],
    [0xffffffff, 0xffff],
    [0xffffffff, 0x0000],
    [0x7fffffff, 0x1234],
  ];
  for (let i = 0; i < pairs.length; i++) {
    const [a, b] = pairs[i];
    const packed = a * 65536 + b;
    const s = rt.t1_put_f64(m, packed, 4);
    assert.ok(s < 0);
    m.v[~s] = i + 100;
  }
  assert.equal(m.size, pairs.length);
  for (let i = 0; i < pairs.length; i++) {
    const [a, b] = pairs[i];
    const packed = a * 65536 + b;
    const s = rt.t1_find_f64(m, packed);
    assert.ok(s >= 0, `missing packed (${a}, ${b})`);
    assert.equal(m.v[s], i + 100);
  }
  const delSlot = rt.t1_del_f64(m, 0xffffffff * 65536 + 0xffff);
  assert.ok(delSlot >= 0);
  assert.equal(rt.t1_find_f64(m, 0xffffffff * 65536 + 0xffff), -1);
  assert.ok(rt.t1_find_f64(m, 0xffffffff * 65536 + 0x0000) >= 0);

  // Set mode (val kind -1)
  const set = rt.t1_new(0, -1, 0);
  assert.equal(set.v, null);
  assert.ok(rt.t1_put_u32(set, 7, -1) < 0);
  assert.ok(rt.t1_put_u32(set, 7, -1) >= 0);
  assert.equal(set.size, 1);
  assert.ok(rt.t1_del_u32(set, 7) >= 0);
  assert.equal(set.size, 0);
});
