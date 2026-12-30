import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import vm from 'node:vm';
import { parse } from 'acorn';
import { minimalShim } from './test-runtime-shim.mjs';

const source = readFileSync(new URL('../runtime/shim.js', import.meta.url), 'utf8');

function runtime(code = source, globals = { TextEncoder, TextDecoder, Uint8Array }) {
  const context = vm.createContext(globals);
  vm.runInContext(code, context);
  return context.__rt;
}

test('minimalShim closes over _blocks cache helpers and parses as ES2018', () => {
  for (const direct of [
    ['alloc', 'dealloc', 'realloc', 'unscale', '_put', 'copy', 'copy_nonoverlapping', 'overwrite', 'addr'],
    ['bstr_bytes', 'bstr_of', 'fstr_out'],
  ]) {
    const extracted = minimalShim([], source, { direct });
    parse(extracted.source, { ecmaVersion: 2018 });
    const rt = runtime(extracted.source);
    assert.ok(rt);
  }
});

test('heap block MRU cache preserves alloc, unscale, realloc, dealloc and use-after-free refusal', () => {
  const rt = runtime();
  const a = rt.alloc(16, 4);
  const b = rt.alloc(32, 4);
  // JSArray backing carries only the internal `_blk` symbol and packed 0..len-1 indices
  // (zero non-index enumerable keys, zero V8 holes).
  assert.deepEqual(Object.getOwnPropertySymbols(a.$b), [rt._blk]);
  assert.deepEqual(Object.getOwnPropertySymbols(b.$b), [rt._blk]);
  assert.deepEqual(Object.keys(a.$b).filter((k) => !/^\d+$/.test(k)), []);
  assert.equal(Object.keys(a.$b).length, 16);

  const ua = rt.unscale(a, 4);
  assert.equal(rt._heap_block(ua.$b).es, 4);
  assert.equal(rt._heap_block(ua.$b).bytes, 16);
  const ub = rt.unscale(b, 8);
  assert.equal(rt._heap_block(ub.$b).es, 8);
  // Cached re-lookup of previous block still works.
  assert.equal(rt._heap_block(ua.$b).es, 4);

  const rb = rt.realloc(ub, 32, 4, 64);
  assert.equal(rt._heap_block(rb.$b).bytes, 64);
  assert.equal(rb.$b.length, 8);

  // Dealloc must evict the MRU cache slot so use-after-free still throws.
  rt.dealloc(ua, 16, 4);
  assert.equal(rt._blocks.has(ua.$b), false);
  assert.throws(() => rt._heap_block(ua.$b), /has been freed/);
  assert.throws(() => rt.dealloc(ua, 16, 4), /cannot be deallocated/);
});

test('copy and copy_nonoverlapping hoist heap check and track _boxes only on heap blocks', () => {
  const rt = runtime();
  const heap = rt.alloc(16, 4);
  const typedHeap = rt.unscale(heap, 4);
  const stackBuf = [undefined, undefined, undefined, undefined];
  const src = [{ x: 1 }, { x: 2 }, { x: 3 }, { x: 4 }];
  const clone = (o) => ({ x: o.x });

  rt.copy_nonoverlapping(typedHeap, { $b: src, $o: 0 }, 4, clone);
  assert.deepEqual([...typedHeap.$b.map((e) => e.x)], [1, 2, 3, 4]);
  assert.equal(rt._boxes.has(typedHeap.$b[0]), true);
  assert.equal(rt._boxes.has(typedHeap.$b[3]), true);

  rt.copy_nonoverlapping({ $b: stackBuf, $o: 0 }, { $b: src, $o: 0 }, 4, clone);
  assert.deepEqual([...stackBuf.map((e) => e.x)], [1, 2, 3, 4]);
  assert.equal(rt._boxes.has(stackBuf[0]), false);

  // Overlapping copy inside heap block with hoisted dIsHeap.
  rt.copy({ $b: typedHeap.$b, $o: 1 }, { $b: typedHeap.$b, $o: 0 }, 3, clone);
  assert.deepEqual([...typedHeap.$b.map((e) => e.x)], [1, 1, 2, 3]);
});

test('overwrite preserves identity, updates structs/arrays, and keeps TAG-object own keys exact', () => {
  const rt = runtime();
  const s = { x: 1, y: 2 };
  rt.overwrite(s, { x: 10, y: 20 });
  assert.deepEqual(s, { x: 10, y: 20 });

  const arr = [1, 2, 3];
  rt.overwrite(arr, [4, 5]);
  assert.deepEqual(arr, [4, 5]);

  const e = { TAG: 'Some', _0: 7, _1: 8 };
  rt.overwrite(e, { TAG: 'None' });
  assert.deepEqual({ ...e }, { TAG: 'None' });
  assert.equal('_0' in e, false);
  rt.overwrite(e, { TAG: 'Some', _0: 9, _1: 10 });
  assert.deepEqual({ ...e }, { TAG: 'Some', _0: 9, _1: 10 });
});

test('standalone jsc CLI runs runtime/shim.js UTF-8 and heap ops without TextEncoder/TextDecoder', (t) => {
  const jsc = '/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc';
  if (!existsSync(jsc)) {
    t.skip('jsc binary not present');
    return;
  }
  const script = `
    const rt = globalThis.__rt;
    const eq = (a, b, m) => { if (a !== b) throw new Error(m + ': ' + a + ' !== ' + b); };
    eq(typeof TextEncoder, 'undefined', 'no TextEncoder');
    eq(typeof TextDecoder, 'undefined', 'no TextDecoder');
    for (const s of ['', '\\ufeff[]', 'Grüße 世界 😀', 'a'.repeat(128), 'é'.repeat(5000), '\\ud800x']) {
      const bs = rt.bstr_in(s);
      const r = rt.bstr_bytes(bs);
      eq(bs.length, r.$l, 'bstr len');
      const want = s.replace(/\\ud800/g, '\\ufffd');
      eq(rt.bstr_out(rt.bstr_of(r.$b, r.$o, r.$l)), want, 'bstr roundtrip');
      eq(rt.fstr_out(r), want, 'fstr roundtrip');
    }
    const p = rt.alloc(16, 4);
    const u = rt.unscale(p, 4);
    u.$b[0] = 99;
    eq(rt._heap_block(u.$b).es, 4, 'es');
    rt.dealloc(u, 16, 4);
    print('ok');
  `;
  const res = spawnSync(jsc, ['runtime/shim.js', '-e', script], { encoding: 'utf8' });
  assert.equal(res.status, 0, res.stderr);
  assert.match(res.stdout, /^ok/m);
});

test('shim hot-path microbenchmarks (printed, not asserted)', () => {
  const context = vm.createContext({ TextEncoder, TextDecoder, Uint8Array });
  vm.runInContext(source, context);
  const rows = vm.runInContext(`(() => {
    const rt = globalThis.__rt;
    const now = () => Date.now();
    const p = rt.unscale(rt.alloc(64, 4), 4);
    const s = { x: 1, y: 2, z: 3 };
    const s32 = 'application/json; charset=utf-8!';
    const b32 = rt.bstr_bytes(s32).$b;
    const bench = (fn, iters) => {
      for (let i = 0; i < 5000; i++) fn(i);
      const t0 = now();
      for (let i = 0; i < iters; i++) fn(i);
      return (now() - t0) + ' ms (' + iters + ' iters)';
    };
    return [
      { op: '_heap_block (cached)', timing: bench(() => rt._heap_block(p.$b), 1000000) },
      { op: 'overwrite struct', timing: bench((i) => rt.overwrite(s, { x: i, y: i + 1, z: i + 2 }), 200000) },
      { op: 'bstr_bytes 32B ASCII', timing: bench(() => rt.bstr_bytes(s32), 100000) },
      { op: 'bstr_of 32B ASCII', timing: bench(() => rt.bstr_of(b32, 0, 32), 100000) },
    ];
  })()`, context);
  console.log('# shim hot-path timing (in-realm)');
  console.table(rows);
});

test('Wave 1A V8 hygiene: packed arrays, monomorphic _blocks/_track_* shapes, and O(N) ustr_reverse', () => {
  const rt = runtime();

  // 1. Packed arrays (no holes: every index 0..len-1 is an own element).
  const a = rt.alloc(16, 4);
  assert.equal(Object.keys(a.$b).length, 16);
  const ta = rt.t_alloc_arr(12, undefined, false);
  assert.equal(Object.keys(ta.$b).length, 12);
  const tr = rt.t_realloc_arr(ta, 32);
  assert.equal(Object.keys(tr.$b).length, 32);
  const big = rt._mk_arr(5000);
  assert.equal(big.length, 5000);
  assert.equal(0 in big && 4999 in big, true);
  rt._grow_arr(big, 10000);
  assert.equal(big.length, 10000);
  assert.equal(9999 in big, true);
  const t1 = rt.t1_new(0, 8, 10);
  assert.equal(Object.keys(t1.v).length, t1.v.length);
  const t1c = rt.t1_clone(t1, 0, 8);
  assert.equal(Object.keys(t1c.v).length, t1c.v.length);

  // 2. Monomorphic `_blocks` shape: `nstr_into_vec` matches `_register` key-for-key in order.
  const vec = rt.nstr_into_vec({ s: 'hello', cap: 8 });
  assert.deepEqual(
    Object.keys(rt._blk_get(vec.buf.inner.ptr.$b)),
    Object.keys(rt._blk_get(a.$b)),
  );

  // 3. Monomorphic `_track_elem` and `_track_field` slot descriptors.
  const arr = [{ x: 1 }, { x: 2 }];
  rt._track_elem(arr, 0, 1);
  rt._track_elem(arr, 1, 16);
  assert.deepEqual(Object.keys(rt._boxes.get(arr[0])), Object.keys(rt._boxes.get(arr[1])));
  assert.equal(rt._boxes.get(arr[0]).$es, undefined);
  assert.equal(rt._boxes.get(arr[1]).$es, 16);

  const obj = { a: { k: 1 }, b: { k: 2 } };
  rt._track_field(obj, 'a', 0, 8);
  rt._track_field(obj, 'b', 8, 32);
  assert.deepEqual(Object.keys(rt._boxes.get(obj.a)), Object.keys(rt._boxes.get(obj.b)));
  assert.equal(rt._boxes.get(obj.a).$ps, undefined);
  assert.equal(rt._boxes.get(obj.b).$ps, 32);

  // 4. O(N) ustr_reverse matches exact UTF-16 code-unit reversal across short & >1024-char spans.
  assert.equal(rt.ustr_reverse('abcdef', 1, 5), 'aedcbf');
  const longStr = 'a'.repeat(500) + '0123456789'.repeat(300) + 'z'.repeat(500);
  const rev = rt.ustr_reverse(longStr, 500, 3500);
  assert.equal(rev.length, longStr.length);
  assert.equal(rev.slice(0, 500), 'a'.repeat(500));
  assert.equal(rev.slice(500, 3500), '9876543210'.repeat(300));
  assert.equal(rev.slice(3500), 'z'.repeat(500));
});
