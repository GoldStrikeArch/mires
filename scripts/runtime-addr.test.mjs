// The synthetic address space (`__rt.addr`, `_addr_mint`): a usize is 32 bits, so bases must be
// given back and carved by size, or a long-running program's millionth allocation is reported as
// a failed one (`addr(p, 1) >>> 0 === 0` in `NonNull::new`).
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import vm from 'node:vm'
import { minimalShim } from './test-runtime-shim.mjs'

const source = await readFile(new URL('../runtime/shim.js', import.meta.url), 'utf8')
function runtime(code = source) {
  const context = vm.createContext({})
  vm.runInContext(code, context)
  return context.__rt
}
// `NonNull::new` on a fresh allocation, exactly as the emitted code spells it.
const nonNull = (rt, p) => rt.addr(p, 1) >>> 0

// Mints well over 2^20 small blocks with interleaved frees, holding a sliding window of live
// blocks, and checks every invariant the pointer model promises for each one.
function churn(rt, total, window, sizes) {
  const live = []
  const owner = new Map()
  let maxAddress = 0
  for (let i = 0; i < total; i++) {
    const size = sizes[i % sizes.length]
    const p = rt.alloc(size, 1)
    const address = nonNull(rt, p)
    if (address === 0) throw new Error(`allocation ${i} of ${size} bytes got the null address`)
    if (address !== rt.addr(p, 1)) throw new Error(`allocation ${i} wrapped past 2^32: ${rt.addr(p, 1)}`)
    if (address < 4096) throw new Error(`allocation ${i} collides with the dangling range: ${address}`)
    if (address === rt._zst_addr) throw new Error(`allocation ${i} was given the zero-sized address`)
    const granule = Math.min(4096, Math.max(16, 2 ** Math.ceil(Math.log2(size))))
    if (address % granule !== 0) throw new Error(`allocation ${i} of ${size} bytes at ${address} is not ${granule}-aligned`)
    if (owner.has(address)) throw new Error(`allocation ${i} duplicates a live block's address ${address}`)
    owner.set(address, p)
    live.push([p, address])
    maxAddress = Math.max(maxAddress, address)
    // Interleaved frees: usually the oldest, sometimes a random live block.
    while (live.length > window) {
      const at = i % 7 === 0 ? (i * 2654435761 >>> 0) % live.length : 0
      const [q, a] = live[at]
      live[at] = live[live.length - 1]
      live.pop()
      if (rt.addr(q, 1) !== a) throw new Error('a live block\'s address moved')
      owner.delete(a)
      rt.dealloc(q, 0, 1)
    }
  }
  for (const [p, a] of live) assert.equal(rt.addr(p, 1), a, 'stable for the block\'s lifetime')
  return { maxAddress, live: live.length }
}

test('more than 2^20 small allocations with interleaved frees: no wrap, no null, no live duplicate', () => {
  const rt = runtime()
  const { maxAddress } = churn(rt, (1 << 20) + 50000, 300, [17, 24, 8, 64, 100, 1, 4096, 33])
  // Reuse keeps the space compact: the window is 300 blocks, so the top stays tiny.
  assert.ok(maxAddress < 64 * 1024 * 1024, `top of the address space reached ${maxAddress}`)
})

test('a large live set of small blocks fits: granules are sized, not 4096 bytes each', () => {
  const rt = runtime()
  // 1.1 million simultaneously live 16-byte blocks would need 4.5 GB of address space at a
  // 4096-byte granule; at 16 bytes they take 18 MB.
  const { maxAddress, live } = churn(rt, 1_100_000, 1_100_000, [16, 12, 8])
  assert.equal(live, 1_100_000)
  assert.ok(maxAddress < 2 ** 26, `top reached ${maxAddress}`)
})

test('the minting this replaced wraps to null after 2^20 blocks', () => {
  const old = source.replace(
    /base = globalThis\.__rt\._addr_mint\(key, [^;]*;/,
    'base = 4096 * (globalThis.__rt._addrOld = (globalThis.__rt._addrOld || 0) + 1);' +
      ' if (base === globalThis.__rt._zst_addr) base = 4096 * ++globalThis.__rt._addrOld;' +
      ' globalThis.__rt._addrs.set(key, base);',
  )
  assert.notEqual(old, source)
  assert.throws(() => churn(runtime(old), (1 << 20) + 10, 300, [17]), /null address|wrapped/)
})

test('a freed block keeps its address for dangling pointers, and the address is reused', () => {
  const rt = runtime()
  const a = rt.alloc(24, 8)
  const address = nonNull(rt, a)
  const element = rt.addr({ $b: a.$b, $o: 3 }, 1)
  assert.equal(element, address + 3)
  rt.dealloc(a, 24, 8)
  assert.equal(rt.addr(a, 1), address, 'a dangling pointer answers the address it had')
  const b = rt.alloc(20, 4)
  assert.equal(nonNull(rt, b), address, 'the freed granule is reused, as a native allocator would')
  const c = rt.alloc(20, 4)
  assert.notEqual(nonNull(rt, c), address)
})

test('a block realloc grows past its granule re-mints instead of overlapping its neighbours', () => {
  const rt = runtime()
  const v = rt.alloc(8, 1)
  const before = nonNull(rt, v)
  const neighbour = rt.alloc(16, 1)
  const next = nonNull(rt, neighbour)
  assert.equal(next, before + 16)
  // Growing within the granule keeps the address.
  const same = rt.realloc(v, 8, 1, 16)
  assert.equal(rt.addr(same, 1), before)
  // Growing past it moves the address (a reallocation may move) to a granule of the new size.
  const grown = rt.realloc(same, 16, 1, 100)
  const after = nonNull(rt, grown)
  assert.notEqual(after, before)
  assert.equal(after % 128, 0)
  assert.ok(after + 100 <= next || after >= next + 16, 'no overlap with the live neighbour')
  assert.equal(rt.addr({ $b: grown.$b, $o: 99 }, 1), after + 99)
  // The old granule is free again.
  assert.equal(nonNull(rt, rt.alloc(16, 1)), before)
})

test('alignment follows the block size; elements stay multiples of their size', () => {
  const rt = runtime()
  for (const [bytes, align] of [[1, 16], [16, 16], [17, 32], [64, 64], [100, 128], [4096, 4096], [10000, 4096]]) {
    const p = rt.alloc(bytes, 1)
    assert.equal(nonNull(rt, p) % align, 0, `${bytes} bytes`)
  }
  // A non-heap buffer (a stack array) is sized by its length and the element size asked.
  const words = [1, 2, 3, 4, 5, 6, 7, 8]
  const at = rt.addr({ $b: words, $o: 2 }, 8)
  assert.equal((at - 16) % 64, 0)
  assert.equal(at % 8, 0)
})

test('the bump never hands out the zero-sized address', () => {
  const rt = runtime()
  rt._addrNext = rt._zst_addr - 16
  assert.equal(nonNull(rt, rt.alloc(16, 1)), rt._zst_addr - 16)
  assert.equal(nonNull(rt, rt.alloc(16, 1)), rt._zst_addr + 4096)
})

test('the alignment gap the bump leaves is reused, not lost', () => {
  const rt = runtime()
  const small = nonNull(rt, rt.alloc(16, 1))
  assert.equal(small, 4096)
  const page = nonNull(rt, rt.alloc(4096, 1))
  assert.equal(page, 8192)
  // [4112, 8192) was carved into 16, 32, ..., 2048-byte free granules.
  assert.equal(nonNull(rt, rt.alloc(2048, 1)), 4096 + 2048)
  assert.equal(nonNull(rt, rt.alloc(16, 1)), 4112)
})

test('the top of the space is used to its last granule, then refused; freed granules still serve', () => {
  const rt = runtime()
  rt._addrNext = 2 ** 32 - 32
  const a = rt.alloc(16, 1)
  assert.deepEqual([nonNull(rt, a), nonNull(rt, rt.alloc(16, 1))], [2 ** 32 - 32, 2 ** 32 - 16])
  assert.throws(() => nonNull(rt, rt.alloc(16, 1)), /address space is exhausted/)
  rt.dealloc(a, 16, 1)
  assert.equal(nonNull(rt, rt.alloc(16, 1)), 2 ** 32 - 32, 'a freed granule is reused even at the top')
})

test('ptr_align_mask matches (addr(p, size) & mask) across all pointer shapes without minting', () => {
  for (const enableBv of [false, true]) {
    const rt = runtime()
    if (!enableBv) rt._bv = null

    const stackArr = [10, 20, 30, 40, 50, 60, 70, 80]
    const bytesU8 = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    const heapPtr = rt.alloc(64, 4)
    const typedHeap = rt.unscale(rt.alloc(64, 4), 4)
    const dangling1 = rt._dangling(1)
    const dangling4 = rt._dangling(4)
    const dangling8 = rt._dangling(8)
    const boxedObj = { a: 1, b: 2 }
    const boxedSlot = rt.box(boxedObj)
    const chunked = rt.chunk_slice({ $b: bytesU8, $o: 1, $l: 10 }, 3, 1)
    const scalarBuf = new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    const scalarView = rt.scale_scalar({ $b: scalarBuf, $o: 1 }, 4, 'u32')
    const splitRaw = new Uint8Array(64)
    const splitBuf = [0, 0, 0, 0]
    if (rt._split_of === null) rt._split_of = new WeakMap()
    rt._split_of.set(splitBuf, { raw: splitRaw, pad: 13, es: 4 })

    const cases = [
      [0, 1],
      [1, 1],
      [5, 1],
      [15, 4],
      [4095, 1],
      [0xfffffffd, 1],
      [null, 1],
      [undefined, 1],
      [undefined, 8],
      [{ $b: stackArr, $o: 0 }, 1],
      [{ $b: stackArr, $o: 1 }, 1],
      [{ $b: stackArr, $o: 3 }, 1],
      [{ $b: stackArr, $o: 5 }, 3],
      [{ $b: stackArr, $o: -1 }, 1],
      [{ $b: stackArr, $o: -3 }, 4],
      [{ $b: bytesU8, $o: 7 }, 1],
      [{ $b: bytesU8, $o: 5, $s: 4 }, 4],
      [heapPtr, 1],
      [{ $b: heapPtr.$b, $o: 9 }, 1],
      [typedHeap, 4],
      [{ $b: typedHeap.$b, $o: 3 }, 4],
      [{ $b: typedHeap.$b, $o: 5, $s: 4 }, 1],
      [dangling1, 1],
      [{ $b: dangling1.$b, $o: 2 }, 1],
      [dangling4, 4],
      [{ $b: dangling4.$b, $o: 1 }, 4],
      [dangling8, 8],
      [{ $pr: { $b: stackArr, $o: 3 }, $ps: 1 }, 4],
      [{ $pr: 7, $ps: 1 }, 4],
      [{ $pr: null, $ps: 1 }, 4],
      [{ $pr: undefined, $ps: 1 }, 4],
      [{ $b: 13, $o: 2 }, 4],
      [boxedSlot, 8],
      [boxedObj, 8],
      [{ $b: chunked.$b, $o: 1 }, 3],
      [{ $b: scalarView.$b, $o: 1 }, 4],
      [{ $b: splitBuf, $o: 0 }, 4],
      [{ $b: splitBuf, $o: 1 }, 4],
      [{ $b: { x: 1 }, $o: 'x', $f: true }, 4],
    ]

    const addrNextBefore = rt._addrNext
    const masks = [1, 3, 7, 15]
    const got = []
    for (const [p, size] of cases) {
      for (const m of masks) {
        got.push(rt.ptr_align_mask(p, size, m))
      }
    }
    // Zero synthetic addresses minted during all ptr_align_mask calls!
    assert.equal(rt._addrNext, addrNextBefore, `enableBv=${enableBv}: ptr_align_mask must not advance _addrNext`)
    assert.equal(rt._addrs.has(stackArr), false, `enableBv=${enableBv}: stackArr must not be minted`)
    assert.equal(rt._addrs.has(bytesU8), false, `enableBv=${enableBv}: bytesU8 must not be minted`)
    assert.equal(rt._addrs.has(heapPtr.$b), false, `enableBv=${enableBv}: heapPtr must not be minted`)
    assert.equal(rt._addrs.has(boxedObj), false, `enableBv=${enableBv}: boxedObj must not be minted`)

    // Now compare every single result against `(rt.addr(p, size) >>> 0) & mask`.
    let idx = 0
    for (const [p, size] of cases) {
      const a = rt.addr(p, size) >>> 0
      for (const m of masks) {
        assert.equal(got[idx], a & m, `enableBv=${enableBv} case idx=${idx} size=${size} mask=${m}`)
        // And after minting, ptr_align_mask must STILL match identically!
        assert.equal(rt.ptr_align_mask(p, size, m), a & m)
        idx += 1
      }
    }

    // Poisoned provenance-less pointer must throw just like addr().
    assert.throws(() => rt.ptr_align_mask({ $b: undefined, $o: NaN }, 1, 3), /no provenance/)
  }
})

test('minimalShim tree-shakes _addr_mint for ptr_align_mask-only and skips _live_addrs without resolve_addr', () => {
  // 1. ptr_align_mask alone must NOT pull in _addr_mint, _addrs, _addrGone, _live_addrs, or resolve_addr.
  const maskOnly = minimalShim(['__rt.ptr_align_mask(p, 1, 3);'], source)
  assert.ok(maskOnly.names.includes('ptr_align_mask'))
  for (const forbidden of ['addr', '_addr_mint', '_addrs', '_addrGone', '_live_addrs', 'resolve_addr']) {
    assert.ok(!maskOnly.names.includes(forbidden), `unexpected member in ptr_align_mask shim: ${forbidden}`)
  }
  const maskRt = runtime(maskOnly.source)
  assert.equal(maskRt.ptr_align_mask({ $b: [1, 2, 3, 4], $o: 3 }, 1, 3), 3)
  assert.equal(maskRt.ptr_align_mask({ $b: [1, 2, 3, 4], $o: 2 }, 4, 15), 8)

  // 2. addr without resolve_addr must NOT pull in resolve_addr and keeps _live_addrs === null.
  const addrOnly = minimalShim(['__rt.addr(p, 4);'], source)
  assert.ok(addrOnly.names.includes('addr'))
  assert.ok(!addrOnly.names.includes('resolve_addr'), 'resolve_addr must be tree-shaken out')
  const addrRt = runtime(addrOnly.source)
  const a1 = addrRt.addr({ $b: [1, 2], $o: 0 }, 4)
  assert.ok(a1 >= 4096)
  assert.equal(addrRt._need_live_addrs, false)
  assert.equal(addrRt._live_addrs, null, '_live_addrs must remain null when resolve_addr is absent')

  // 3. addr + resolve_addr activates lazy _live_addrs on first mint.
  const withResolve = minimalShim(['__rt.addr(p, 4); __rt.resolve_addr(a, 4);'], source)
  assert.ok(withResolve.names.includes('resolve_addr'))
  const resRt = runtime(withResolve.source)
  assert.equal(resRt._need_live_addrs, true)
  assert.equal(resRt._live_addrs, null, '_live_addrs stays null until first mint')
  const arr = [10, 20, 30]
  const addr = resRt.addr({ $b: arr, $o: 1 }, 4)
  assert.notEqual(resRt._live_addrs, null)
  const resolved = resRt.resolve_addr(addr, 4)
  assert.equal(resolved.$b, arr)
  assert.equal(resolved.$o, 1)
})

test('resolve_addr handles heap and live non-heap buffers and rejects freed/recycled addresses', () => {
  const rt = runtime()
  // Heap block: resolve -> dealloc -> must not resolve -> reuse -> resolves to new block.
  const h1 = rt.alloc(32, 4)
  const u1 = rt.unscale(h1, 4)
  u1.$b[2] = 777
  const a1 = rt.addr({ $b: u1.$b, $o: 2 }, 4)
  const r1 = rt.resolve_addr(a1, 4)
  assert.equal(r1.$b, u1.$b)
  assert.equal(r1.$o, 2)
  rt.dealloc(u1, 32, 4)
  assert.equal(rt.resolve_addr(a1, 4), a1, 'freed heap address must not resolve')
  const h2 = rt.alloc(32, 4)
  const u2 = rt.unscale(h2, 4)
  u2.$b[2] = 888
  assert.equal(rt.addr({ $b: u2.$b, $o: 2 }, 4), a1)
  const r2 = rt.resolve_addr(a1, 4)
  assert.equal(r2.$b, u2.$b)
  assert.equal(r2.$b[r2.$o], 888)

  // Live non-heap buffer resolves cleanly.
  const stack = [11, 22, 33, 44]
  const sa = rt.addr({ $b: stack, $o: 3 }, 4)
  const sr = rt.resolve_addr(sa, 4)
  assert.equal(sr.$b, stack)
  assert.equal(sr.$o, 3)
})

test('tight synchronous loop of 5,000,000 non-heap addr mints finishes fast with bounded memory', async () => {
  const extracted = minimalShim(['__rt.addr(p, 4);'], source, { module: true })
  const rt = await import(`data:text/javascript;base64,${Buffer.from(extracted.source).toString('base64')}`)
  const heapBefore = process.memoryUsage().heapUsed
  const t0 = Date.now()
  let checksum = 0
  for (let i = 0; i < 5_000_000; i++) {
    checksum = (checksum + rt.addr({ $b: [i], $o: 0 }, 4)) | 0
  }
  const elapsedMs = Date.now() - t0
  const heapDeltaMB = (process.memoryUsage().heapUsed - heapBefore) / (1024 * 1024)
  assert.ok(typeof checksum === 'number')
  // Bounded per-turn FinalizationRegistry cap keeps heap growth well below old ~412 MB leak.
  assert.ok(heapDeltaMB < 80, `expected bounded heap delta (<80 MB), got ${heapDeltaMB.toFixed(1)} MB`)
  // 5M * 16B = 80 MB out of 4 GiB synthetic space — nowhere near exhaustion.
  assert.ok(rt._addrNext < 256 * 1024 * 1024, `_addrNext grew unexpectedly to ${rt._addrNext}`)
  assert.equal(rt._live_addrs, null, '_live_addrs stays null when resolve_addr is tree-shaken out')
  assert.ok(elapsedMs < 5_000, `5M sync non-heap mints took too long: ${elapsedMs} ms`)
})

test('tight synchronous loop of 10,000,000 ptr_align_mask calls does zero minting and finishes fast', async () => {
  const extracted = minimalShim(['__rt.ptr_align_mask(p, 1, 3);'], source, { module: true })
  const rt = await import(`data:text/javascript;base64,${Buffer.from(extracted.source).toString('base64')}`)
  const t0 = Date.now()
  let sum = 0
  for (let i = 0; i < 10_000_000; i++) {
    sum += rt.ptr_align_mask({ $b: [i & 255, (i + 1) & 255, (i + 2) & 255, (i + 3) & 255], $o: i & 3 }, 1, 3)
  }
  const elapsedMs = Date.now() - t0
  assert.equal(sum, 10_000_000 / 4 * (0 + 1 + 2 + 3))
  assert.equal('_addrNext' in rt, false, '_addrNext/_addr_mint must be tree-shaken out')
  assert.ok(elapsedMs < 5_000, `10M ptr_align_mask took ${elapsedMs} ms`)
})

test('chunk_slice accepts uninitialized POD Vec spare capacity and rejects indirect heap blocks', () => {
  const rt = runtime()
  // Uninitialized POD byte heap block (`Vec<u8>::with_capacity(64)` spare capacity, all `undefined`).
  const raw = rt.alloc(64, 1)
  const cs = rt.chunk_slice({ $b: raw.$b, $o: 16, $w: 16 }, 3, 16)
  assert.equal(cs.$l, 3)
  cs.$b[0] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
  assert.equal(raw.$b[16], 1)
  assert.equal(raw.$b[31], 16)

  // Heap block carrying indirect (cloneable) elements must still refuse chunk granularity.
  const ind = rt.alloc(32, 8)
  const indBlock = rt._blk_get(ind.$b)
  indBlock.cl = (x) => ({ ...x })
  assert.throws(
    () => rt.chunk_slice({ $b: ind.$b, $o: 0, $w: 2 }, 2, 2),
    /holds no \[E; 2\] elements/,
  )
})

test('_addrs preserves distinctness across struct clones, prototypes, and frozen buffers', () => {
  const rt = runtime()
  // Plain struct cloned with spread or Object.assign must NOT inherit the original address.
  const s1 = { x: 1, y: 2 }
  const a1 = rt.addr(s1, 8)
  const s2 = { ...s1 }
  const s3 = Object.assign({}, s1)
  assert.equal(rt._addrs.has(s1), true)
  assert.equal(rt._addrs.has(s2), false)
  assert.equal(rt._addrs.has(s3), false)
  assert.notEqual(rt.addr(s2, 8), a1)
  assert.notEqual(rt.addr(s3, 8), a1)
  assert.deepEqual(Object.keys(s1), ['x', 'y'])

  // Prototype child must NOT inherit its prototype's synthetic address.
  const child = Object.create(s1)
  assert.equal(rt._addrs.has(child), false)
  assert.notEqual(rt.addr(child, 8), a1)

  // Frozen/non-extensible buffers fall back cleanly to WeakMap without throwing.
  const frozenArr = Object.freeze([10, 20, 30])
  const frozenObj = Object.freeze({ k: 7 })
  const fa = rt.addr({ $b: frozenArr, $o: 0 }, 4)
  const fo = rt.addr(frozenObj, 4)
  assert.ok(fa >= 4096)
  assert.ok(fo >= 4096)
  assert.notEqual(fa, fo)
  assert.equal(rt.addr({ $b: frozenArr, $o: 0 }, 4), fa)
  assert.equal(rt.addr(frozenObj, 4), fo)
  assert.equal(rt._addrs.has(frozenArr), true)
  assert.equal(rt._addrs.delete(frozenArr), true)
  assert.equal(rt._addrs.has(frozenArr), false)
})

test('32-bit pointer wrapping agrees across offset, addr, ptr_eq, ptr_cmp, and ptr_is_null', () => {
  for (const enableBv of [false, true]) {
    const rt = runtime()
    if (!enableBv) rt._bv = null

    // Numeric & ZST wrapping arithmetic (`>>> 0` + exact 32-bit Math.imul).
    assert.equal(rt.offset(0, -1, 1), 4294967295)
    assert.equal(rt.offset(0xffffffff, 1, 1), 0)
    assert.equal(rt.offset(0, -1, 4), 4294967292)
    assert.equal(rt.offset(0xfffffffc, 1, 4), 0)
    assert.equal(rt.offset(0, 0xffffffff, 16777216), 4278190080)
    assert.equal(rt.offset(undefined, 0, 4), undefined)
    assert.equal(rt.offset(undefined, 1, 0), undefined)
    assert.equal(rt.offset(undefined, -1, 1), rt._zst_addr - 1)
    assert.equal(rt.offset(undefined, -(rt._zst_addr + 1), 1), 4294967295)
    assert.equal(rt.offset(undefined, 0xe0000000, 1), 0)

    // `addr` wraps numeric, dangling, and buffer addresses modulo 2^32.
    assert.equal(rt.addr(-1, 1), 4294967295)
    assert.equal(rt.addr(4294967296, 1), 0)
    const d4 = rt._dangling(4)
    const dNeg = rt.offset(d4, -2, 4)
    assert.equal(rt.addr(dNeg, 4), 4294967292)

    const buf = new Uint8Array(16)
    const base = rt.addr({ $b: buf, $o: 0 }, 1)
    assert.equal(base, 4096)
    const negWrap = { $b: buf, $o: -5000 }
    const negNoWrap = { $b: buf, $o: -1 }
    const negZero = { $b: buf, $o: -base }
    const posWrap = { $b: buf, $o: 0xffffffff }
    assert.equal(rt.addr(negWrap, 1), (base - 5000) >>> 0)
    assert.equal(rt.addr(negNoWrap, 1), base - 1)
    assert.equal(rt.addr(negZero, 1), 0)
    assert.equal(rt.addr(posWrap, 1), base - 1)

    // `ptr_eq` agrees with unsigned 32-bit addresses across numeric, null, ZST, and wrapped slots.
    assert.equal(rt.ptr_eq(rt.offset(0, -1, 1), 4294967295), true)
    assert.equal(rt.ptr_eq(-1, 4294967295), true)
    assert.equal(rt.ptr_eq(4294967296, 0), true)
    assert.equal(rt.ptr_eq(null, 0), true)
    assert.equal(rt.ptr_eq(undefined, rt._zst_addr), true)
    assert.equal(rt.ptr_eq(null, undefined), false)
    assert.equal(rt.ptr_eq(negNoWrap, posWrap), true)
    assert.equal(rt.ptr_eq(negZero, 0), true)
    assert.equal(rt.ptr_eq(0, negZero), true)
    assert.equal(rt.ptr_is_null(negZero, 1), true)
    const u32 = new Uint32Array(4)
    assert.equal(rt.ptr_eq({ $b: u32, $o: -1 }, { $b: u32, $o: 0x3fffffff }), true)
    assert.equal(rt.ptr_eq({ $b: u32, $o: 0 }, { $b: u32, $o: 0x40000000 }), true)

    // `ptr_cmp` agrees with unsigned 32-bit addresses even on same-buffer wraparound.
    assert.equal(rt.ptr_cmp(0, 4294967295, 1), -1)
    assert.equal(rt.ptr_cmp(4294967295, 0, 1), 1)
    assert.equal(rt.ptr_cmp(-1, 0, 1), 1)
    assert.equal(rt.ptr_cmp(-1, 4294967295, 1), 0)
    assert.equal(rt.ptr_cmp({ $b: buf, $o: 0 }, negWrap, 1), -1)
    assert.equal(rt.ptr_cmp(negWrap, { $b: buf, $o: 0 }, 1), 1)
    assert.equal(rt.ptr_cmp({ $b: buf, $o: 0 }, negNoWrap, 1), 1)
    assert.equal(rt.ptr_cmp(negNoWrap, { $b: buf, $o: 0 }, 1), -1)
    assert.equal(rt.ptr_cmp(negZero, { $b: buf, $o: 0 }, 1), -1)
    assert.equal(rt.ptr_cmp(negZero, 0, 1), 0)
    assert.equal(rt.ptr_cmp(posWrap, { $b: buf, $o: 0 }, 1), -1)
    assert.equal(rt.ptr_cmp(d4, dNeg, 4), -1)
    assert.equal(rt.ptr_cmp(dNeg, d4, 4), 1)

    // Prefix pointers with distinct `$ps` on the same buffer compare by exact byte address.
    const arr = [1, 2, 3, 4]
    assert.equal(rt.ptr_cmp({ $pr: { $b: arr, $o: 1 }, $ps: 8 }, { $pr: { $b: arr, $o: 2 }, $ps: 4 }, 1), 0)

    // Top-of-space one-past-end wraps to 0 and orders below base.
    const topRt = runtime()
    if (!enableBv) topRt._bv = null
    topRt._addrNext = 2 ** 32 - 16
    const topBuf = new Uint8Array(16)
    const topBase = topRt.addr({ $b: topBuf, $o: 0 }, 1)
    assert.equal(topBase, 2 ** 32 - 16)
    assert.equal(topRt.addr({ $b: topBuf, $o: 16 }, 1), 0)
    assert.equal(topRt.ptr_cmp({ $b: topBuf, $o: 0 }, { $b: topBuf, $o: 16 }, 1), 1)
    assert.equal(topRt.ptr_cmp({ $b: topBuf, $o: 16 }, { $b: topBuf, $o: 0 }, 1), -1)
  }
})

test('_live_addrs uses WeakRef without 512-slot eviction and _addrGone reclaims >64 non-heap buffers/turn', async () => {
  // 1. Live non-heap buffers beyond 512 stay resolvable and are not strongly retained.
  const rt = runtime()
  const kept = []
  const addrs = []
  for (let i = 0; i < 1200; i++) {
    const arr = [i, i + 1]
    kept.push(arr)
    addrs.push(rt.addr({ $b: arr, $o: 1 }, 4))
  }
  assert.equal('nhRing' in rt._live_addrs, false)
  for (const idx of [0, 1, 511, 512, 777, 1199]) {
    const resolved = rt.resolve_addr(addrs[idx], 4)
    assert.equal(resolved.$b, kept[idx], `live non-heap buffer #${idx} must not be evicted`)
    assert.equal(resolved.$o, 1)
    const entry = rt._live_addrs.byBase.get(addrs[idx] - 4)
    assert.equal(typeof entry.ref.deref, 'function', 'non-heap entry must hold WeakRef, not strong buf')
    assert.equal(entry.ref.deref(), kept[idx])
    assert.equal(entry.buf, undefined)
  }

  // 2. When `_need_live_addrs === false`, small (<=4KiB) non-heap mints skip
  //    FinalizationRegistry below the 1 GiB high-water mark (0x40000000) while
  //    >4KiB spans always register. Once `_addrNext > 0x40000000` (or when
  //    `_need_live_addrs === true`), 100% of small non-heap mints register and
  //    reclaim cleanly with zero leak, even without setTimeout.
  let frCallback = null
  const registeredHeld = []
  class MockFR {
    constructor(cb) { frCallback = cb }
    register(_target, held) { registeredHeld.push(held) }
  }
  const ctx = vm.createContext({ FinalizationRegistry: MockFR, WeakRef })
  vm.runInContext(source, ctx)
  const mrt = ctx.__rt
  mrt._need_live_addrs = false

  // Below 1 GiB high-water mark: 10,000 small non-heap mints skip FR, 50 large (>4KiB) register.
  for (let i = 0; i < 10_000; i++) {
    mrt.addr({ $b: [i], $o: 0 }, 4)
  }
  for (let i = 0; i < 50; i++) {
    mrt.addr({ $b: new Uint8Array(8192), $o: 0 }, 1)
  }
  assert.equal(registeredHeld.length, 50, 'below 1 GiB without resolve_addr, only >4KiB spans register')
  while (registeredHeld.length > 0) {
    frCallback(registeredHeld.pop())
  }

  // Above 1 GiB high-water mark: 100,000 small non-heap mints register 100% and reclaim cleanly.
  mrt._addrNext = 0x40000000 + 4096
  for (let i = 0; i < 100_000; i++) {
    mrt.addr({ $b: [i], $o: 0 }, 4)
  }
  assert.equal(registeredHeld.length, 100_000, 'above 1 GiB high-water mark, all 100k small non-heap mints must register')
  const peakNext = mrt._addrNext

  // Simulate GC finalizing all 100,000 buffers.
  while (registeredHeld.length > 0) {
    frCallback(registeredHeld.pop())
  }
  // Next 100,000 small non-heap mints reuse reclaimed granules with ZERO bump growth!
  for (let i = 0; i < 100_000; i++) {
    mrt.addr({ $b: [i], $o: 0 }, 4)
  }
  assert.equal(mrt._addrNext, peakNext, 'reclaimed granules must be reused without growing _addrNext')
  assert.equal(registeredHeld.length, 100_000)

  // Microtask turn reset works when setTimeout is unavailable.
  await Promise.resolve()
  assert.equal(mrt._addrNext, peakNext)

  // When `_need_live_addrs === true` (resolve_addr active), small non-heap mints register immediately even below 1 GiB.
  const ctx2 = vm.createContext({ FinalizationRegistry: MockFR, WeakRef })
  const liveHeld = []
  ctx2.FinalizationRegistry = class {
    register(_target, held) { liveHeld.push(held) }
  }
  vm.runInContext(source, ctx2)
  assert.equal(ctx2.__rt._need_live_addrs, true)
  for (let i = 0; i < 20; i++) {
    ctx2.__rt.addr({ $b: [i], $o: 0 }, 4)
  }
  assert.equal(liveHeld.length, 20, 'with resolve_addr active, small non-heap mints register immediately')
})
