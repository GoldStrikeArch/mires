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
