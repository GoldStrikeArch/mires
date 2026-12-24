// Runtime tests for World-2 linear memory (13_world2_heap.js TLSF/coalescing/UAF/direct views),
// element-stride pointer ops (03_ptr_ops.js), and alloc_raw_u8 / _addr_release gating (08_heap.js).
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import { types as utilTypes } from 'node:util'
import vm from 'node:vm'

const manifestUrl = new URL('../runtime/shim/manifest.json', import.meta.url)
const manifest = JSON.parse(await readFile(manifestUrl, 'utf8'))
const parts = await Promise.all(
  manifest.map((name) => readFile(new URL(`../runtime/shim/${name}`, import.meta.url), 'utf8')),
)
const assembledSource = parts.join('')

function createRuntime({ polluteProto = false } = {}) {
  const context = vm.createContext({})
  if (polluteProto) {
    vm.runInContext(
      'Object.prototype.x = 123; Object.prototype[0] = 999; Object.prototype.length = 777;',
      context,
    )
  }
  vm.runInContext(assembledSource, context)
  return { context, rt: context.__rt }
}

test('TLSF O(1) allocation and 4-way boundary-tag coalescing across size classes without heap growth', () => {
  const { rt } = createRuntime()
  // Warm up allocator so initial 4 MiB linear buffer is bound.
  const seed = rt.w2_alloc(64, 8)
  assert.ok((seed >>> 0) >= 0x80000000, 'World-2 address must have bit 31 set')
  const initialBytes = rt._w2_u8.byteLength
  rt.w2_dealloc(seed, 64, 8)

  // Allocate 4 adjacent blocks A, B, C, D (guard D keeps C from merging into wilderness top).
  const a = rt.w2_alloc(128, 8)
  const b = rt.w2_alloc(256, 8)
  const c = rt.w2_alloc(512, 8)
  const guard = rt.w2_alloc(64, 8)

  // Write distinct bytes to verify no overlap.
  const u8 = rt._w2_u8
  u8.fill(0x11, a & 0x7fffffff, (a & 0x7fffffff) + 128)
  u8.fill(0x22, b & 0x7fffffff, (b & 0x7fffffff) + 256)
  u8.fill(0x33, c & 0x7fffffff, (c & 0x7fffffff) + 512)
  u8.fill(0x44, guard & 0x7fffffff, (guard & 0x7fffffff) + 64)

  // Case 1 + 2 + 3: Free A (no merge), then C (no merge), then B (coalesces BOTH prev A and next C!).
  rt.w2_dealloc(a, 128, 8)
  rt.w2_dealloc(c, 512, 8)
  rt.w2_dealloc(b, 256, 8)

  // Now A+B+C must have merged into a single >896-byte free block starting at `a`.
  const merged = rt.w2_alloc(880, 8)
  assert.equal(merged >>> 0, a >>> 0, '3-way coalesced block must be reused at base A')
  // Guard block untouched.
  assert.equal(u8[guard & 0x7fffffff], 0x44)
  rt.w2_dealloc(merged, 880, 8)
  rt.w2_dealloc(guard, 64, 8)

  // Large size-class churn (16B..128KB) with repeated alloc+free must stabilize after round 0
  // (round 0 grows initial 128 KiB heap once to fit ~175 KiB live set; rounds 1..29 must not grow).
  const sizes = [16, 24, 48, 96, 200, 512, 2048, 8192, 32768, 131072]
  let capAfterRound0 = 0
  for (let round = 0; round < 30; round++) {
    const live = []
    for (const sz of sizes) {
      const p = rt.w2_alloc(sz, 8)
      rt._w2_u8[p & 0x7fffffff] = round & 0xff
      rt._w2_u8[(p & 0x7fffffff) + sz - 1] = (round ^ 0x5a) & 0xff
      live.push([p, sz])
    }
    // Free in alternating order to exercise forward & backward coalescing.
    for (let i = 0; i < live.length; i += 2) rt.w2_dealloc(live[i][0], live[i][1], 8)
    for (let i = 1; i < live.length; i += 2) rt.w2_dealloc(live[i][0], live[i][1], 8)
    if (round === 0) capAfterRound0 = rt._w2_u8.byteLength
  }
  assert.equal(
    rt._w2_u8.byteLength,
    capAfterRound0,
    'repeated TLSF alloc/coalesce cycles must not leak or grow heap',
  )
  assert.ok(initialBytes > 0)
})

test('over-aligned World-2 allocations (32..4096) honor alignment and reuse blocks in O(1)', () => {
  const { rt } = createRuntime()
  const seed = rt.w2_alloc(64, 64)
  const initialBytes = rt._w2_u8.byteLength
  rt.w2_dealloc(seed, 64, 64)

  const aligns = [16, 32, 64, 128, 256, 4096]
  for (const align of aligns) {
    for (let i = 0; i < 100; i++) {
      const p = rt.w2_alloc(align, align)
      assert.ok((p >>> 0) >= 0x80000000)
      assert.equal((p & (align - 1)) >>> 0, 0, `pointer must be ${align}-byte aligned`)
      const off = p & 0x7fffffff
      rt._w2_u8[off] = 0xa5
      rt._w2_u8[off + align - 1] = 0x5a
      rt.w2_dealloc(p, align, align)
    }
  }
  assert.equal(
    rt._w2_u8.byteLength,
    initialBytes,
    'over-aligned alloc/dealloc reuse must not leak or grow heap',
  )
})

test('w2_realloc handles shrink-split, grow-at-top, grow-into-free-successor, and move-after-free-prev', () => {
  const { rt } = createRuntime()

  // 1. Shrink-split: 256B -> 32B preserves prefix, clears tail live bits, and frees tail for reuse.
  const p = rt.w2_alloc(256, 8)
  const guard = rt.w2_alloc(32, 8)
  for (let i = 0; i < 32; i++) rt._w2_u8[(p & 0x7fffffff) + i] = i + 1
  const shrunk = rt.w2_realloc(p, 256, 8, 32)
  assert.equal(shrunk >>> 0, p >>> 0, 'shrink should stay in place')
  for (let i = 0; i < 32; i++) assert.equal(rt._w2_u8[(shrunk & 0x7fffffff) + i], i + 1)
  // Tail must no longer be live!
  assert.throws(() => rt.w2_check_live((shrunk + 64) >>> 0), 'freed shrink tail must fail UAF check')
  assert.doesNotThrow(() => rt.w2_check_live(shrunk))
  assert.doesNotThrow(() => rt.w2_check_live((shrunk + 24) >>> 0))

  // 2. Grow-into-free-successor: re-growing `shrunk` back to 192B absorbs the split tail in place!
  const regrown = rt.w2_realloc(shrunk, 32, 8, 192)
  assert.equal(regrown >>> 0, shrunk >>> 0, 'grow into free successor should stay in place')
  for (let i = 0; i < 32; i++) assert.equal(rt._w2_u8[(regrown & 0x7fffffff) + i], i + 1)
  assert.doesNotThrow(() => rt.w2_check_live((regrown + 160) >>> 0))

  // 3. Moving realloc when predecessor is free (tests PREV_FREE re-read after allocRaw!).
  const prev = rt.w2_alloc(512, 8)
  const mid = rt.w2_alloc(64, 8)
  const blocker = rt.w2_alloc(64, 8)
  for (let i = 0; i < 64; i++) rt._w2_u8[(mid & 0x7fffffff) + i] = (i * 3) & 0xff
  rt.w2_dealloc(prev, 512, 8) // prev is now free, and big enough for mid's grown 256B!
  const moved = rt.w2_realloc(mid, 64, 8, 256)
  for (let i = 0; i < 64; i++) assert.equal(rt._w2_u8[(moved & 0x7fffffff) + i], (i * 3) & 0xff)
  // Old `mid` is now freed, `blocker` is live; freeing everything must coalesce cleanly without corruption.
  rt.w2_dealloc(moved, 256, 8)
  rt.w2_dealloc(blocker, 64, 8)
  rt.w2_dealloc(regrown, 192, 8)
  rt.w2_dealloc(guard, 32, 8)

  // 4. Grow-at-top: block at wilderness top grows in place.
  const topBlk = rt.w2_alloc(64, 8)
  for (let i = 0; i < 64; i++) rt._w2_u8[(topBlk & 0x7fffffff) + i] = 0x77
  const topGrown = rt.w2_realloc(topBlk, 64, 8, 512)
  assert.equal(topGrown >>> 0, topBlk >>> 0, 'block at top should grow in place')
  for (let i = 0; i < 64; i++) assert.equal(rt._w2_u8[(topGrown & 0x7fffffff) + i], 0x77)
  rt.w2_dealloc(topGrown, 512, 8)
})

test('direct module-level _w2_* views bind lazily and refresh across heap grow()', () => {
  const { rt } = createRuntime()
  assert.equal(rt._w2_u8, null, 'views start null before first World-2 allocation')
  assert.equal(rt._w2_i32, null)
  assert.equal(rt._w2_dv, null)
  assert.equal(rt._w2_live, null)

  const p1 = rt.w2_alloc(64, 8)
  const initialCap = rt._w2_u8.byteLength
  assert.ok(utilTypes.isUint8Array(rt._w2_u8))
  assert.ok(utilTypes.isInt8Array(rt._w2_i8))
  assert.ok(utilTypes.isInt16Array(rt._w2_i16))
  assert.ok(utilTypes.isUint16Array(rt._w2_u16))
  assert.ok(utilTypes.isInt32Array(rt._w2_i32))
  assert.ok(utilTypes.isUint32Array(rt._w2_u32))
  assert.ok(utilTypes.isFloat32Array(rt._w2_f32))
  assert.ok(utilTypes.isFloat64Array(rt._w2_f64))
  assert.ok(utilTypes.isDataView(rt._w2_dv))
  assert.ok(utilTypes.isUint32Array(rt._w2_live))

  // Write direct i32/f64 values through the top-level bindings.
  const i32Idx = (p1 << 1) >>> 3
  rt._w2_i32[i32Idx] = -123456789
  rt._w2_i32[i32Idx + 1] = 0x12345678
  rt._w2_f64[((p1 + 16) << 1) >>> 4] = 3.141592653589793

  // Trigger heap grow() beyond initial 4 MiB capacity.
  const big = rt.w2_alloc(initialCap + 1024, 8)
  assert.ok(rt._w2_u8.byteLength > initialCap, 'heap must have grown')
  const newBuf = rt._w2_u8.buffer
  assert.equal(rt._w2_i8.buffer, newBuf)
  assert.equal(rt._w2_i16.buffer, newBuf)
  assert.equal(rt._w2_u16.buffer, newBuf)
  assert.equal(rt._w2_i32.buffer, newBuf)
  assert.equal(rt._w2_u32.buffer, newBuf)
  assert.equal(rt._w2_f32.buffer, newBuf)
  assert.equal(rt._w2_f64.buffer, newBuf)
  assert.equal(rt._w2_dv.buffer, newBuf)
  assert.ok(rt._w2_live.length >= (rt._w2_u8.byteLength >>> 8))

  // Earlier data survived grow() copy verbatim.
  assert.equal(rt._w2_i32[(p1 << 1) >>> 3], -123456789)
  assert.equal(rt._w2_i32[((p1 << 1) >>> 3) + 1], 0x12345678)
  assert.equal(rt._w2_f64[((p1 + 16) << 1) >>> 4], 3.141592653589793)

  rt.w2_dealloc(big, initialCap + 1024, 8)
  rt.w2_dealloc(p1, 64, 8)
})

test('UAF live bitmap aborts deterministically at base and interior offsets after dealloc and on double-free', () => {
  const { rt } = createRuntime()
  const p = rt.w2_alloc(64, 8)

  // Live at base and every interior offset.
  for (const off of [0, 4, 8, 16, 24, 48, 60]) {
    assert.doesNotThrow(() => rt.w2_check_live((p + off) >>> 0), `live at +${off}`)
  }

  // Dealloc clears live bits across entire allocation.
  rt.w2_dealloc(p, 64, 8)
  for (const off of [0, 4, 8, 16, 24, 48, 60]) {
    assert.throws(() => rt.w2_check_live((p + off) >>> 0), `freed at +${off} must abort`)
  }

  // Double-free aborts.
  assert.throws(() => rt.w2_dealloc(p, 64, 8), 'double free must abort')

  // Non-World-2 pointers (bit 31 clear) abort.
  assert.throws(() => rt.w2_check_live(0), 'null pointer must fail w2_check_live')
  assert.throws(() => rt.w2_check_live(4), 'dangling pointer must fail w2_check_live')
})

test('03_ptr_ops.js element-stride fixes for copy, copy_nonoverlapping, write_bytes, and offset_from on World-2', () => {
  const { rt } = createRuntime()

  // 1. copy_nonoverlapping with stride 4 (u32) and stride 8 (u64/f64).
  const src = rt.w2_alloc(64, 8)
  const dst = rt.w2_alloc(64, 8)
  for (let i = 0; i < 8; i++) {
    rt._w2_u32[((src << 1) >>> 3) + i] = 0x10000000 + i * 0x01010101
  }
  rt.copy_nonoverlapping(dst, src, 8, undefined, true, 4)
  for (let i = 0; i < 8; i++) {
    assert.equal(
      rt._w2_u32[((dst << 1) >>> 3) + i],
      0x10000000 + i * 0x01010101,
      `u32 element ${i} must copy all 4 bytes`,
    )
  }

  // Stride 8 (f64).
  for (let i = 0; i < 4; i++) {
    rt._w2_f64[((src << 1) >>> 4) + i] = (i + 1) * 1.25
  }
  rt.copy_nonoverlapping(dst, src, 4, undefined, true, 8)
  for (let i = 0; i < 4; i++) {
    assert.equal(rt._w2_f64[((dst << 1) >>> 4) + i], (i + 1) * 1.25, `f64 element ${i}`)
  }

  // 2. Overlapping `copy` (both forward and backward overlap) with stride 4.
  for (let i = 0; i < 8; i++) rt._w2_u32[((src << 1) >>> 3) + i] = i + 10
  rt.copy((src + 8) >>> 0, src, 6, undefined, true, 4) // shift right by 2 u32s
  assert.deepEqual(
    Array.from(rt._w2_u32.subarray((src << 1) >>> 3, ((src << 1) >>> 3) + 8)),
    [10, 11, 10, 11, 12, 13, 14, 15],
  )

  // 3. write_bytes with stride 4: count = 6 u32s -> 24 bytes filled, byte 24 untouched!
  const fillBlk = rt.w2_alloc(64, 8)
  const fillOff = fillBlk & 0x7fffffff
  rt._w2_u8.fill(0x00, fillOff, fillOff + 64)
  rt.write_bytes(fillBlk, 0xab, 6, undefined, 4)
  for (let i = 0; i < 24; i++) {
    assert.equal(rt._w2_u8[fillOff + i], 0xab, `byte ${i} should be filled`)
  }
  assert.equal(rt._w2_u8[fillOff + 24], 0x00, 'byte 24 past count*stride must remain untouched')

  // 4. offset_from with strides 1, 4, 8 (positive and negative).
  assert.equal(rt.offset_from((src + 7) >>> 0, src, 1), 7)
  assert.equal(rt.offset_from((src + 20) >>> 0, src, 4), 5)
  assert.equal(rt.offset_from(src, (src + 24) >>> 0, 8), -3)

  // 5. Mixed W2 <-> W1 typed-array copy_nonoverlapping with stride 4.
  const w1Buf = new Uint32Array([111, 222, 333, 444])
  const w1Ptr = { $b: w1Buf, $o: 0 }
  rt.copy_nonoverlapping(dst, w1Ptr, 4, undefined, true, 4)
  assert.deepEqual(
    Array.from(rt._w2_u32.subarray((dst << 1) >>> 3, ((dst << 1) >>> 3) + 4)),
    [111, 222, 333, 444],
  )
  const w1Out = new Uint32Array(4)
  rt.copy_nonoverlapping({ $b: w1Out, $o: 0 }, dst, 4, undefined, true, 4)
  assert.deepEqual(Array.from(w1Out), [111, 222, 333, 444])

  rt.w2_dealloc(fillBlk, 64, 8)
  rt.w2_dealloc(dst, 64, 8)
  rt.w2_dealloc(src, 64, 8)
})

test('08_heap.js alloc_raw_u8 avoids Proxy on scalar views and dealloc gates _addr_release', () => {
  const { rt } = createRuntime()

  // 1. alloc_raw_u8 & alloc_raw_u8_zeroed return Uint8Array and native zero-copy scalar views (ZERO Proxy!).
  const p = rt.alloc_raw_u8(64, 8)
  assert.ok(utilTypes.isUint8Array(p.$b), 'alloc_raw_u8 must back with Uint8Array')
  assert.equal(p.$b.length, 64)
  assert.equal(p.$o, 0)

  const pz = rt.alloc_raw_u8_zeroed(32, 8)
  assert.ok(utilTypes.isUint8Array(pz.$b))
  assert.ok(pz.$b.every((b) => b === 0))

  const u32View = rt.unscale_scalar(p, 4, () => 0, 'u32')
  assert.equal(utilTypes.isProxy(u32View.$b), false, 'u32 view over alloc_raw_u8 must NOT be a Proxy')
  assert.ok(utilTypes.isUint32Array(u32View.$b), 'u32 view over alloc_raw_u8 must be native Uint32Array')
  u32View.$b[0] = 0x11223344
  assert.deepEqual(Array.from(p.$b.subarray(0, 4)), [0x44, 0x33, 0x22, 0x11])

  // Realloc preserves Uint8Array backing and existing contents.
  const grown = rt.realloc(p, 64, 8, 128)
  assert.ok(utilTypes.isUint8Array(grown.$b), 'realloc of alloc_raw_u8 must preserve Uint8Array')
  assert.equal(grown.$b.length, 128)
  assert.deepEqual(Array.from(grown.$b.subarray(0, 4)), [0x44, 0x33, 0x22, 0x11])

  // Dealloc marks block freed so subsequent unscale_scalar aborts.
  rt.dealloc(grown, 128, 8)
  assert.throws(() => rt.unscale_scalar(grown, 4, () => 0, 'u32'), 'UAF on freed alloc_raw_u8 must abort')
  rt.dealloc(pz, 32, 8)

  // 2. _addr_release WeakMap gating: dealloc on unminted block skips _addr_release even when
  // _has_minted_addrs is true from another block!
  const minted = rt.alloc(32, 8)
  const unminted = rt.alloc(32, 8)
  const addrA = rt.addr(minted, 1) >>> 0
  assert.ok(addrA >= 4096)

  let releaseCalls = 0
  const origRelease = rt._addr_release
  rt._addr_release = function (buf) {
    releaseCalls++
    return origRelease.call(this, buf)
  }

  rt.dealloc(unminted, 32, 8)
  assert.equal(releaseCalls, 0, 'dealloc of unminted block must skip _addr_release')

  rt.dealloc(minted, 32, 8)
  assert.equal(releaseCalls, 1, 'dealloc of minted block must invoke _addr_release once')
})

test('World-2 TLSF and alloc_raw_u8 remain sound under polluted Object.prototype', () => {
  const { rt } = createRuntime({ polluteProto: true })
  const a = rt.w2_alloc(64, 16)
  const b = rt.w2_alloc(128, 64)
  rt._w2_u32[(a << 1) >>> 3] = 0xdeadbeef
  rt._w2_u32[(b << 1) >>> 3] = 0xcafebabe
  const b2 = rt.w2_realloc(b, 128, 64, 256)
  assert.equal(rt._w2_u32[(b2 << 1) >>> 3], 0xcafebabe)
  rt.w2_dealloc(a, 64, 16)
  rt.w2_dealloc(b2, 256, 64)
  assert.throws(() => rt.w2_check_live(a))

  const raw = rt.alloc_raw_u8(32, 8)
  const v = rt.unscale_scalar(raw, 4, () => 0, 'u32')
  assert.equal(utilTypes.isProxy(v.$b), false)
  v.$b[0] = 42
  assert.equal(raw.$b[0], 42)
  rt.dealloc(raw, 32, 8)
})

test('ptr_eq and addr reset element stride when unwrapping erased scalar_view on alloc_raw_u8', () => {
  const { rt } = createRuntime()
  const raw = rt.alloc_raw_u8(8, 2)
  const u16 = rt.unscale_scalar(raw, 2, () => 0, 'u16')
  const u16At1 = { $b: u16.$b, $o: 1 }
  const u16Erased = rt.erase(u16At1, 2, 'u16')
  const u8At2 = { $b: raw.$b, $o: 2 }

  assert.equal(rt.ptr_eq(u16Erased, u8At2), true)
  assert.equal(rt.ptr_eq(u8At2, u16Erased), true)
  assert.equal(rt.addr(u16Erased, 1), rt.addr(u8At2, 1))
  assert.equal(rt.ptr_eq(u16Erased, { $b: raw.$b, $o: 4 }), false)
  rt.dealloc(raw, 8, 2)
})

test('realloc unwraps _pod_unbyte_of view pointer back to live heap block', () => {
  const { rt } = createRuntime()
  const raw = rt.alloc_raw_u8(8, 2)
  raw.$b[0] = 0x11
  raw.$b[1] = 0x22
  const dag = [0, ['s', [], [0, 'a', 0, 1], [1, 'b', 0, 1]]]
  const uv = rt.pod_unbyte_view(raw, 2, dag)
  assert.equal(uv.$b[0].a, 0x11)
  assert.equal(uv.$b[0].b, 0x22)
  const grown = rt.realloc(uv, 8, 2, 16)
  assert.equal(grown.$b[0], 0x11)
  assert.equal(grown.$b[1], 0x22)
  rt.dealloc(grown, 16, 2)
})

test('World-2 aligned/unaligned i64/u64, word-scanned compare_bytes, self/overlap copy, and zero-alloc header validation', () => {
  const { rt } = createRuntime()

  // 1. Aligned + unaligned i64/u64 loads/stores (including negative i64 and max u64).
  const buf = rt.w2_alloc(128, 16)
  const cases = [
    [0, 0x0123456789abcdefn, 0x0123456789abcdefn],
    [1, 0xfedcba9876543210n, -0x0123456789abcdefn - 1n],
    [2, 0xffffffffffffffffn, -1n],
    [3, 0x8000000000000000n, -0x8000000000000000n],
    [8, 0x00000000ffffffffn, 0x00000000ffffffffn],
  ]
  for (const [delta, uval, ival] of cases) {
    const p = (buf + delta) >>> 0
    rt.w2_store_i64(p, uval)
    assert.equal(rt.w2_load_u64(p), uval, `u64 at +${delta}`)
    assert.equal(rt.w2_load_i64(p), ival, `i64 at +${delta}`)
  }

  // 2. compare_bytes: equal-offset early exit, aligned >= 8 word scan, tail diffs, unaligned, unsigned high byte, mixed W1/W2.
  const a = rt.w2_alloc(64, 8)
  const b = rt.w2_alloc(64, 8)
  rt.write_bytes(a, 0x42, 64)
  rt.write_bytes(b, 0x42, 64)
  assert.equal(rt.compare_bytes(a, a, 64), 0, 'equal offset early exit')
  assert.equal(rt.compare_bytes(a, b, 64), 0, 'equal aligned 64-byte word scan')
  // Diff in tail byte after aligned words (byte 13 of 15-byte compare)
  rt.w2_store_i8((b + 13) >>> 0, 0x43)
  assert.equal(rt.compare_bytes(a, b, 15), -1, 'diff in tail byte')
  assert.equal(rt.compare_bytes(b, a, 15), 1, 'reverse diff in tail byte')
  // Diff in middle word (byte 9 of 32-byte compare)
  rt.w2_store_i8((b + 13) >>> 0, 0x42)
  rt.w2_store_i8((b + 9) >>> 0, 0x41)
  assert.equal(rt.compare_bytes(a, b, 32), 1, 'diff in aligned middle word')
  // Unsigned byte order: 0x80 > 0x7f
  rt.w2_store_i8((a + 4) >>> 0, 0x80)
  rt.w2_store_i8((b + 4) >>> 0, 0x7f)
  assert.equal(rt.compare_bytes(a, b, 16), 1, '0x80 must sort > 0x7f unsigned')
  // Unaligned W2 compare
  assert.equal(rt.compare_bytes((a + 1) >>> 0, (b + 1) >>> 0, 12), 1, 'unaligned W2 compare')
  // Mixed W2 <-> W1 compare
  const w1 = new Uint8Array(16).fill(0x42)
  w1[4] = 0x80
  assert.equal(rt.compare_bytes(a, { $b: w1, $o: 0 }, 8), 0, 'mixed W2/W1 equal')
  w1[7] = 0x99
  assert.equal(rt.compare_bytes(a, { $b: w1, $o: 0 }, 8), -1, 'mixed W2/W1 less')

  // 3. Self-copy, backward overlap copy, and small/large mixed W2<->W1 byte copy.
  for (let i = 0; i < 40; i++) rt.w2_store_i8((a + i) >>> 0, i + 1)
  rt.copy(a, a, 40) // self-copy no-op
  assert.equal(rt.w2_load_u8(a), 1)
  rt.copy(a, (a + 4) >>> 0, 16) // backward overlap
  assert.equal(rt.w2_load_u8(a), 5)
  assert.equal(rt.w2_load_u8((a + 15) >>> 0), 20)
  const w1Small = new Uint8Array(12)
  rt.copy_nonoverlapping({ $b: w1Small, $o: 0 }, a, 12)
  assert.deepEqual(Array.from(w1Small), [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
  const w1Big = new Uint8Array(40)
  rt.copy_nonoverlapping({ $b: w1Big, $o: 0 }, a, 40)
  assert.equal(w1Big[0], 5)
  assert.equal(w1Big[39], 40)
  rt.copy_nonoverlapping(b, { $b: w1Small, $o: 0 }, 12)
  assert.equal(rt.compare_bytes(a, b, 12), 0)

  // 4. Zero-alloc validateLiveHeader: realloc shrink/grow + double-free & bad-pointer aborts.
  const r1 = rt.w2_alloc(32, 8)
  rt.w2_store_i32(r1, 0x13572468)
  const r2 = rt.w2_realloc(r1, 32, 8, 128)
  assert.equal(rt.w2_load_i32(r2), 0x13572468)
  const r3 = rt.w2_realloc(r2, 128, 8, 16)
  assert.equal(rt.w2_load_i32(r3), 0x13572468)
  rt.w2_dealloc(r3, 16, 8)
  assert.throws(() => rt.w2_dealloc(r3, 16, 8), 'double-free must abort')
  assert.throws(() => rt.w2_check_live(r3), 'UAF check_live must abort')
  assert.throws(() => rt.w2_dealloc((a + 3) >>> 0, 64, 8), 'misaligned dealloc must abort')

  rt.w2_dealloc(a, 64, 8)
  rt.w2_dealloc(b, 64, 8)
  rt.w2_dealloc(buf, 128, 16)
})

test('05_pod_views.js Symbol-backed _field_view, field_ptr reuse, zero-alloc unproject_field_or, and edge cases', () => {
  for (const polluteProto of [false, true]) {
    for (const fastSym of [false, true]) {
      const { rt } = createRuntime({ polluteProto })
      rt._fast_sym = fastSym

      // 1. Single-key inline cache + metadata update + multi-key Map promotion.
      const obj = { a: 10, b: 20 }
      const fvA1 = rt._field_view(obj, 'a', 4, false, 8)
      const fvA2 = rt._field_view(obj, 'a', 99, true, 16)
      assert.equal(fvA1, fvA2, 'single-key cache must return identical view')
      assert.equal(fvA1[0], 10)
      fvA1[0] = 11
      assert.equal(obj.a, 11)
      const infoA = rt._field_view_of.get(fvA1)
      assert.equal(infoA.obj, obj)
      assert.equal(infoA.key, 'a')
      assert.equal(infoA.bo, 4, 'first bo preserved')
      assert.equal(infoA.f, true, 'f flag promoted')
      assert.equal(infoA.ps, 16, 'ps takes max')

      const fvB = rt._field_view(obj, 'b', 8, false)
      assert.notEqual(fvB, fvA1)
      assert.equal(rt._field_view(obj, 'a'), fvA1, 'key a retained after multi-key Map promotion')
      assert.equal(rt._field_view(obj, 'b'), fvB, 'key b cached in promoted Map')
      fvB[0] = 22
      assert.equal(obj.b, 22)

      // 2. Prototype child isolation: child must NOT inherit parent's _field_view or _field_view_of.
      const child = Object.create(obj)
      child.a = 77
      const fvChild = rt._field_view(child, 'a', 4, false)
      assert.notEqual(fvChild, fvA1, 'prototype child must get its own field view')
      assert.equal(fvChild[0], 77)
      assert.equal(rt._field_view_of.get(Object.create(fvA1)), undefined, 'child of view must not inherit _field_view_of')

      // 3. Frozen/sealed objects fall back cleanly to WeakMap.
      const frozen = Object.freeze({ x: 42, y: 99 })
      const fvFx1 = rt._field_view(frozen, 'x', 0, false)
      const fvFx2 = rt._field_view(frozen, 'x', 0, false)
      assert.equal(fvFx1, fvFx2)
      assert.equal(fvFx1[0], 42)
      const fvFy = rt._field_view(frozen, 'y', 4, false)
      assert.equal(fvFy[0], 99)
      assert.equal(rt._field_view(frozen, 'x'), fvFx1)

      // 4. field_ptr mode 1 slot reuse + unproject_field / unproject_field_or container_of recovery.
      const arcInner = { strong: 1, weak: 1, data: { v: 123 } }
      const arcSlot = rt.box(arcInner)
      const fp1 = rt.field_ptr(arcSlot, 'data', 1, 8)
      const fp2 = rt.field_ptr(arcSlot, 'data', 1, 8)
      assert.equal(fp1, fp2, 'mode-1 field_ptr must reuse identical slot')
      const backed = rt.offset(rt.thin(fp1, 1), -8, 1)
      assert.equal(rt.unproject_field(backed, ['data', 8, 16]), arcSlot)
      let fallbackRan = false
      assert.equal(
        rt.unproject_field_or(backed, ['data', 8, 16], () => {
          fallbackRan = true
          return null
        }),
        arcSlot,
      )
      assert.equal(fallbackRan, false)
      const fbRes = rt.unproject_field_or(backed, ['other', 8, 16], (q) => ({ fellBack: q }))
      assert.equal(fbRes.fellBack, backed)

      // 5. Out-of-bounds copy (>1 element) on plain-object _field_view must still abort in _run.
      assert.throws(
        () => rt.copy({ $b: fvA1, $o: 0 }, { $b: [1, 2], $o: 0 }, 2),
        'copy of 2 elements into 1-element _field_view must abort',
      )

      // 6. imbl hot path: bare erased field data -> thin(data, 1) -> inline -8 offset -> unproject_field_or,
      //    plus direct [0]/.length/addr/ptr_eq/ptr_cmp and frozen/prototype-child slot safety.
      const dataObj = arcInner.data
      const tBare1 = rt.thin(dataObj, 1)
      const tBare2 = rt.thin(dataObj, 1)
      const tSlot = rt.thin(fp1, 1)
      assert.equal(tBare1.$o, 0)
      assert.equal(tBare1.$b, tBare2.$b, 'repeat thin(bareData, 1) must reuse cached _FieldView')
      assert.equal(tBare1.$b, tSlot.$b, 'thin(fieldSlot, 1) must match thin(bareData, 1) view')
      assert.equal(tBare1.$b.length, 1)
      assert.equal(tBare1.$b[0], dataObj)
      const replacedData = { v: 456 }
      tBare1.$b[0] = replacedData
      assert.equal(arcInner.data, replacedData)
      tBare1.$b[0] = dataObj
      const inlineBacked = { $b: tBare1.$b, $o: tBare1.$o + -8, $s: tBare1.$s }
      assert.equal(rt.unproject_field(inlineBacked, ['data', 8, 16]), arcSlot)
      assert.equal(rt.unproject_field_or(inlineBacked, ['data', 8, 16], () => null), arcSlot)
      assert.equal(rt.ptr_eq(tBare1, tSlot), true)
      assert.equal(rt.ptr_cmp(tBare1, inlineBacked, 1) > 0, true)
      assert.ok(rt.addr(tBare1, 1) >= 4096)

      const frozenSlot = Object.freeze({ $b: obj, $o: 'a', $f: 1, $bo: 4 })
      const tFrozen1 = rt.thin(frozenSlot, 1)
      const tFrozen2 = rt.thin(frozenSlot, 1)
      assert.equal(tFrozen1.$b, tFrozen2.$b, 'frozen slot must still hit object _field_view cache')
      const childSlot = Object.create(fp1)
      childSlot.$o = 'strong'
      const tChildSlot = rt.thin(childSlot, 1)
      assert.notEqual(tChildSlot.$b, tSlot.$b, 'prototype-child slot with different key must not reuse parent view')
      assert.equal(tChildSlot.$b[0], 1)

      // 7. _pod_byte_view single-entry Symbol cache + shared Proxy handler + lazy byte paths + fallback.
      const byteDag = [0, ['s', [], [0, 'a', 0, 1], [1, 'b', 0, 1], [2, 'c', 0, 1], [3, 'd', 0, 1]]]
      const byteDagEq = [0, ['s', [], [0, 'a', 0, 1], [1, 'b', 0, 1], [2, 'c', 0, 1], [3, 'd', 0, 1]]]
      const u32Dag = ['u32', ['s', [], [0, 'w', 0, 4]]]
      const podInner = { strong: 1, data: { a: 0x11, b: 0x22, c: 0x80, d: 0xff } }
      const podSlot = rt.box(podInner)
      const podFp = rt.field_ptr(podSlot, 'data', 1, 8)
      const pbv1 = rt.pod_byte_view(podFp, 4, byteDag, false)
      const pbv2 = rt.pod_byte_view(podFp, 4, byteDag, false)
      const pbvEq = rt.pod_byte_view(podFp, 4, byteDagEq, false)
      assert.equal(pbv1.$b, pbv2.$b, 'repeat pod_byte_view with same DAG must hit inline cache')
      assert.equal(pbv1.$b, pbvEq.$b, 'structurally equal DAG must return identical pod_byte_view')
      const pbvBack = { $b: pbv1.$b, $o: pbv1.$o + -8 }
      assert.equal(rt.unproject_field_or(pbvBack, ['data', 8, 16], () => null), podSlot)
      assert.equal(pbv1.$b.length, 4)
      assert.equal(0 in pbv1.$b, true)
      assert.equal(4 in pbv1.$b, false)
      assert.equal(pbv1.$b[0], 0x11)
      assert.equal(pbv1.$b[2], 0x80)
      pbv1.$b[1] = 0x7f
      assert.equal(podInner.data.b, 0x7f)
      assert.throws(() => pbv1.$b[4], 'OOB read on pod_byte_view must abort')
      const pbvSigned = rt.pod_byte_view(podFp, 4, byteDag, true)
      assert.notEqual(pbvSigned.$b, pbv1.$b)
      assert.equal(pbvSigned.$b[2], -128)
      assert.equal(rt.pod_byte_view(podFp, 4, byteDag, false).$b, pbv1.$b)
      assert.equal(rt.pod_byte_view(podFp, 4, byteDag, true).$b, pbvSigned.$b)
      const unb1 = rt.pod_unbyte_view(pbv1, 4, byteDag)
      assert.equal(unb1.$b, podInner)
      assert.equal(unb1.$o, 'data')
      const unbEq = rt.pod_unbyte_view(pbv1, 4, byteDagEq)
      assert.equal(unbEq.$b, podInner)
      assert.equal(unbEq.$o, 'data')

      // General u32 DAG read/write through shared Proxy handler.
      const u32Arr = [{ w: 0x12345678 }]
      const pbvU32 = rt.pod_byte_view({ $b: u32Arr, $o: 0 }, 4, u32Dag, false)
      assert.equal(pbvU32.$b[0], 0x78)
      assert.equal(pbvU32.$b[3], 0x12)
      pbvU32.$b[0] = 0xab
      assert.equal(u32Arr[0].w, 0x123456ab)

      // Prototype-child & frozen object isolation for _pod_byte_view.
      const podChild = Object.create(podInner)
      podChild.data = { a: 1, b: 2, c: 3, d: 4 }
      const pbvChild = rt._pod_byte_view(podChild, 4, byteDag, false, 'data')
      assert.notEqual(pbvChild, pbv1.$b, 'prototype child must get its own _pod_byte_view')
      assert.equal(pbvChild[0], 1)
      assert.equal(pbv1.$b[0], 0x11)
      const podFrozen = Object.freeze({ data: { a: 9, b: 8, c: 7, d: 6 } })
      const pbvFz1 = rt._pod_byte_view(podFrozen, 4, byteDag, false, 'data')
      const pbvFz2 = rt._pod_byte_view(podFrozen, 4, byteDag, false, 'data')
      assert.equal(pbvFz1, pbvFz2, 'frozen buf must reuse WeakMap-cached _pod_byte_view')
      assert.equal(pbvFz1[0], 9)
    }
  }
})

test('w2_static allocates permanently-live aligned bytes and rejects dealloc/realloc across heap growth', () => {
  for (const polluteProto of [false, true]) {
  const { rt } = createRuntime({ polluteProto })
  const emptyBytes = new Uint8Array([0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff])
  const pStatic = rt.w2_static(emptyBytes, 16)
  assert.ok(pStatic >= 0x80000000, 'w2_static must return a World-2 linear address')
  assert.equal(pStatic & 15, 0, 'w2_static must respect 16-byte alignment')
  assert.equal(rt.w2_check_live(pStatic), pStatic)
  assert.equal(rt.w2_check_live((pStatic + 8) >>> 0), (pStatic + 8) >>> 0)
  assert.equal(rt.w2_load_u32(pStatic), 0xffffffff)
  assert.equal(rt.w2_load_u32((pStatic + 4) >>> 0), 0xffffffff)
  assert.equal(rt.w2_load_u32((pStatic + 12) >>> 0), 0xffffffff)

  // Dealloc and realloc must fail closed on a static block.
  assert.throws(() => rt.w2_dealloc(pStatic, 16, 16), /does not name a live allocation/)
  assert.throws(() => rt.w2_realloc(pStatic, 16, 16, 32), /does not name a live allocation/)
  assert.equal(rt.w2_check_live(pStatic), pStatic, 'failed dealloc must leave static block live')

  // Over-aligned static (> MIN_BLK lead) must keep TLSF coalescing sound with surrounding allocs.
  const pre = rt.w2_alloc(24, 8)
  const pAligned64 = rt.w2_static(new Uint8Array([0x11, 0x22, 0x33, 0x44]), 64)
  assert.equal(pAligned64 & 63, 0, 'w2_static must respect 64-byte alignment')
  const post = rt.w2_alloc(24, 8)
  rt.w2_dealloc(pre, 24, 8)
  rt.w2_dealloc(post, 24, 8)
  assert.equal(rt.w2_load_u32(pAligned64), 0x44332211)
  assert.throws(() => rt.w2_dealloc(pAligned64, 4, 64), /does not name a live allocation/)

  // Simulate hashbrown EMPTY_GROUP + Global::allocate + slice_from_parts + as_mut_ptr + write_bytes + Group::load + dealloc,
  // including forcing a linear heap growth (>128 KiB) while the static block stays intact.
  const big = rt.w2_alloc(200 * 1024, 16)
  assert.equal(rt.w2_load_u32(pStatic), 0xffffffff, 'w2_static bytes must survive heap growth')
  assert.equal(rt.w2_load_u32(pAligned64), 0x44332211, 'second w2_static must survive heap growth')
  rt.w2_dealloc(big, 200 * 1024, 16)

  // Hashbrown-shaped flow: allocate table (buckets + ctrl), wrap via slice_from_parts, extract raw ptr,
  // fill ctrl with 0xFF (EMPTY), load Group u64 via _w2_u32, store a bucket u32, and dealloc.
  const tableBytes = 64 + 16 // 16 u32 buckets (64B) + 16 ctrl bytes (16B)
  const rawAlloc = rt.w2_alloc(tableBytes, 8)
  const slice = rt.slice_from_parts(rt.pod_field_byte(rawAlloc, tableBytes), tableBytes, 1)
  assert.equal(slice.$l, tableBytes)
  assert.equal(ArrayBuffer.isView(slice.$b), true)
  const basePtr = (slice.$o | -2147483648) >>> 0
  assert.equal(basePtr, rawAlloc)
  const ctrlPtr = (basePtr + 64) >>> 0
  const ctrlOff = ctrlPtr & 0x7fffffff
  rt._w2_u8.fill(0xff, ctrlOff, ctrlOff + 16)
  // Mark slot 3 occupied with tag 0x5a and store bucket index 42 at ctrl - 4*(3+1)
  rt._w2_u8[ctrlOff + 3] = 0x5a
  const bucketPtr = (ctrlPtr - 16) >>> 0
  rt.w2_store_i32(bucketPtr, 42)
  assert.equal(rt.w2_load_u32(ctrlPtr), 0x5affffff)
  assert.equal(rt.w2_load_u32((ctrlPtr + 4) >>> 0), 0xffffffff)
  assert.equal(rt.w2_load_u32(bucketPtr), 42)
  rt.w2_dealloc(basePtr, tableBytes, 8)
  assert.throws(() => rt.w2_check_live(ctrlPtr), /freed/)
  assert.equal(rt.w2_check_live(pStatic), pStatic, 'EMPTY_GROUP static must stay live after table dealloc')
  }
})

test('runtime/shim.js preserves ES2018 syntax compatibility (no BigInt literals)', () => {
  for (const part of ['03_ptr_ops.js', '05_pod_views.js', '13_world2_heap.js']) {
    const idx = manifest.indexOf(part)
    assert.ok(idx >= 0, `${part} must be in manifest`)
    const src = parts[idx]
    const stripped = src.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '').replace(/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'/g, '')
    assert.equal(/\b(?:0x[0-9a-fA-F]+|\d+)n\b/.test(stripped), false, `${part} must not use ES2020 BigInt literals`)
  }
})
