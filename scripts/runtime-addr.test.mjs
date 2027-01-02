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

test('ptr_eq uses layout offsets for fields projected through a POD element view', () => {
  for (const boxed of [false, true]) {
    const rt = runtime()
    const outer = { first: { x: 1, y: 2 }, second: { x: 1, y: 2 } }
    const parent = boxed ? rt.erase_indirect(rt.box(outer), 16) : outer
    const pair = [0, ['s', [], [0, 'x', 0, 1], [1, 'y', 0, 1]]]
    const field = (name, offset) => ({ $b: outer, $o: name, $f: 1, $bo: offset })
    const project = (p, i) => rt.erase(rt.pod_elem_view(p, 2, pair, i), 4, 'u32')
    const first = project(field('first', 0), 0)
    const next = project(field('first', 0), 1)
    const second = project(field('second', 8), 0)
    const check = (a, b, expected) => {
      assert.equal(rt.ptr_eq(a, b), expected)
      assert.equal(rt.ptr_eq(b, a), expected)
    }
    check(parent, first, true)
    check(parent, next, false)
    check(parent, second, false)
    check(parent, field('first', undefined), false)
    check({ ...outer }, first, false)
    check(field('second', 8), second, true)
    // The same field can be named by a slot lacking explicit layout metadata.
    check(field('second', undefined), rt.erase(field('second', 8), 8), true)
    check(field('first', undefined), first, true)
    check(field('first', undefined), next, false)
  }
})

test('ptr_eq follows live, owned, zero-offset fields after pointer erasure', () => {
  const rt = runtime()
  const outer = { first: { nested: { x: 1 } }, second: { nested: { x: 1 } } }
  const first = rt._track_field(outer, 'first', 0, 8)
  const nested = rt._track_field(first, 'nested', 0, 4)
  const second = rt._track_field(outer, 'second', 4, 8)
  assert.equal(rt.ptr_eq(outer, first), true)
  assert.equal(rt.ptr_eq(nested, outer), true)
  assert.equal(rt.ptr_eq(outer, second), false)
  assert.equal(rt.ptr_eq(outer, { $b: outer, $o: 'first', $bo: 0 }), true)
  const holder = { reference: nested }
  assert.equal(rt.ptr_eq(holder, nested), false)
  outer.first = { nested: { x: 1 } }
  assert.equal(rt.ptr_eq(outer, nested), false)
  const a = {}
  const b = { child: a }
  a.child = b
  rt._track_field(a, 'child', 0, 4)
  rt._track_field(b, 'child', 0, 4)
  assert.equal(rt.ptr_eq(a, b), false)
})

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

test('chunk_slice supports arbitrary JS Array chunks (including non-scalar/indirect) and fails closed on invalid buffers', () => {
  const rt = runtime()
  // 1. Uninitialized POD byte heap block (`Vec<u8>::with_capacity(64)` spare capacity, all `undefined`).
  const raw = rt.alloc(64, 1)
  const cs = rt.chunk_slice({ $b: raw.$b, $o: 16, $w: 16 }, 3, 16)
  assert.equal(cs.$l, 3)
  cs.$b[0] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
  assert.equal(raw.$b[16], 1)
  assert.equal(raw.$b[31], 16)

  // 2. Indirect/non-scalar JS Array chunks (`String`, `&str`, structs, `(i32, String)` tuples, `Option`).
  const s0 = { s: 'aa', cap: 2 }
  const s1 = { s: 'bb', cap: 2 }
  const s2 = { s: 'cc', cap: 2 }
  const s3 = { s: 'dd', cap: 2 }
  const ind = rt.alloc(32, 8)
  const indBlock = rt._blk_get(ind.$b)
  indBlock.cl = (x) => ({ ...x })
  indBlock.es = 8
  rt._put(ind.$b, 0, s0, true)
  rt._put(ind.$b, 1, s1, true)
  rt._put(ind.$b, 2, s2, true)
  rt._put(ind.$b, 3, s3, true)
  const ics = rt.chunk_slice({ $b: ind.$b, $o: 0, $w: 2 }, 2, 2)
  assert.equal(ics.$l, 2)
  assert.equal(ics.$b[0][0], s0)
  assert.equal(ics.$b[0][1], s1)
  assert.equal(ics.$b[1][0], s2)
  assert.equal(ics.$b[1][1], s3)

  // Mutating an element through the chunk view aliases storage and updates `_boxes`.
  const sFresh = { s: 'zz', cap: 2 }
  ics.$b[0][1] = sFresh
  assert.equal(ind.$b[1], sFresh)
  assert.equal(rt._boxes.get(sFresh).$b, ind.$b)
  assert.equal(rt._boxes.get(sFresh).$o, 1)

  // Whole-chunk swap through `read_array` + `write_array` + `overwrite` preserves `_boxes` and overlap safety.
  const snap0 = rt.read_array({ $b: ics.$b, $o: 0 }, 2)
  const snap1 = rt.read_array({ $b: ics.$b, $o: 1 }, 2)
  rt.write_array({ $b: ics.$b, $o: 0 }, snap1)
  rt.overwrite(ics.$b[1], snap0)
  assert.deepEqual([ind.$b[0], ind.$b[1], ind.$b[2], ind.$b[3]], [s2, s3, s0, sFresh])
  assert.equal(rt._boxes.get(s2).$o, 0)
  assert.equal(rt._boxes.get(s3).$o, 1)
  assert.equal(rt._boxes.get(s0).$o, 2)
  assert.equal(rt._boxes.get(sFresh).$o, 3)

  // Tuples `(i32, String)` and `&str` plain JS arrays work via `as_chunks` / `as_chunks_mut` / `array_windows`.
  const pairs = [[1, { s: 'one', cap: 3 }], [2, { s: 'two', cap: 3 }], [3, { s: 'three', cap: 5 }]]
  const pcs = rt.chunk_slice({ $b: pairs, $o: 0, $w: 2 }, 1, 2)
  assert.equal(pcs.$b[0][0][0], 1)
  assert.equal(pcs.$b[0][1][1].s, 'two')
  // Overlapping window copy (`win1 = win0`) moves cleanly without clobbering.
  const w0 = rt._element_view(pairs, 0, 2)
  const w1 = rt._element_view(pairs, 1, 2)
  rt.overwrite(w1, w0)
  assert.deepEqual(pairs.map((p) => p[0]), [1, 1, 2])

  // References `&T` pointing to another buffer must NOT have their `_boxes` clobbered when stored in a ref slice.
  const otherBuf = [{ k: 10 }, { k: 20 }]
  rt._track_elem(otherBuf, 0, 4)
  const refArr = [otherBuf[0], otherBuf[1]]
  const rcs = rt.chunk_slice({ $b: refArr, $o: 0, $w: 2 }, 1, 2)
  rcs.$b[0][1] = otherBuf[0]
  assert.equal(rt._boxes.get(otherBuf[0]).$b, otherBuf)
  assert.equal(rt._boxes.get(otherBuf[0]).$o, 0)

  // Fail-closed guards remain active: scaled `$s`, mismatched `$w`, OOB, non-array, freed.
  assert.throws(
    () => rt.chunk_slice({ $b: ind.$b, $o: 0, $s: 8, $w: 2 }, 1, 2),
    /holds no \[E; 2\] elements/,
  )
  assert.throws(
    () => rt.chunk_slice({ $b: ind.$b, $o: 0, $w: 3 }, 1, 2),
    /holds no \[E; 2\] elements/,
  )
  assert.throws(
    () => rt.chunk_slice({ $b: pairs, $o: 0, $w: 2 }, 2, 2),
    /holds no \[E; 2\] elements/,
  )
  assert.throws(
    () => rt.chunk_slice({ $b: { notArr: true }, $o: 0, $w: 2 }, 1, 2),
    /holds no \[E; 2\] elements/,
  )
  rt.dealloc(ind, 32, 8)
  assert.throws(
    () => rt.chunk_slice({ $b: ind.$b, $o: 0, $w: 2 }, 1, 2),
    /freed/,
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

test('Bug 1a/1b/1c/1d: struct field offsets, Rc identity-by-route, array strides, in-place growth, and >4KiB reuse', () => {
  for (const enableBv of [false, true]) {
    const rt = runtime()
    if (!enableBv) rt._bv = null

    // 1a. Struct field offsets (`&s.b - &s.a == 4, 8, 16`), large struct >16B granule, tuples, and nested fields.
    const s = { a: 1, b: 2, c: 3n, d: 4 }
    const pa = { $b: s, $o: 'a', $bo: 0, $ps: 24 }
    const pb = { $b: s, $o: 'b', $bo: 4, $ps: 24 }
    const pc = { $b: s, $o: 'c', $bo: 8, $ps: 24 }
    const pd = { $b: s, $o: 'd', $bo: 16, $ps: 24 }
    const aa = rt.addr(pa, 4)
    const ab = rt.addr(pb, 4)
    const ac = rt.addr(pc, 8)
    const ad = rt.addr(pd, 4)
    assert.equal((ab - aa) >>> 0, 4)
    assert.equal((ac - aa) >>> 0, 8)
    assert.equal((ad - aa) >>> 0, 16)
    assert.equal(rt.addr_diff(pb, pa, 4), 4)
    assert.equal(rt.addr_diff(pd, pa, 4), 16)
    assert.equal(rt.ptr_cmp(pa, pb, 4), -1)
    assert.equal(rt.ptr_cmp(pd, pc, 4), 1)
    // Neighbor object minted immediately after must NOT collide with `s.d` (+16) because `$ps: 24` reserved 32B.
    const neighbor = { x: 9 }
    const aNeighbor = rt.addr(neighbor, 4)
    assert.ok(aNeighbor >= aa + 32 || aNeighbor + 16 <= aa, `neighbor ${aNeighbor} overlapped struct [${aa}, ${aa + 24})`)

    // Reordered tuple `(u8, u64)` where field 1 is at offset 0 and field 0 is at offset 8.
    const tup = [7, 42n]
    const pt1 = { $b: tup, $o: 1, $bo: 0 }
    const pt0 = { $b: tup, $o: 0, $bo: 8 }
    assert.equal((rt.addr(pt0, 1) - rt.addr(pt1, 8)) >>> 0, 8)
    assert.equal(rt.ptr_cmp(pt1, pt0, 1), -1)

    // Nested struct `Outer { head: u64, inner: Inner { x: u32, y: u32 } }` via `_track_field`.
    const outer = { head: 0n, inner: { x: 1, y: 2 } }
    const innerRef = rt._track_field(outer, 'inner', 8, 16)
    assert.equal(innerRef, outer.inner)
    const py = { $b: innerRef, $o: 'y', $bo: 4 }
    assert.equal((rt.addr(py, 4) - rt.addr(outer, 16)) >>> 0, 12)
    assert.equal((rt.addr(py, 4) - rt.addr(innerRef, 8)) >>> 0, 4)
    assert.equal((rt.addr(innerRef, 8) - rt.addr(outer, 16)) >>> 0, 8)

    // 1b. `Rc` identity-by-route (`p as usize === p as *const u8 as usize === (&*rc) as usize`).
    // Indirect aggregate `Rc<MyStruct>`:
    const rcAggBuf = rt.alloc(24, 8)
    const rcAggInner = { strong: { _0: 1 }, weak: { _0: 1 }, value: { v: 99 } }
    rt._put(rcAggBuf.$b, 0, rcAggInner, true)
    const pAgg = rt.field_ptr(rcAggBuf, 'value', 1, 8)
    const pAggU8 = rt.scale(pAgg, 8)
    const pAggErased = rt.erase(pAgg, 8)
    const aAgg1 = rt.addr(pAgg, 8)
    const aAgg2 = rt.addr(pAggU8, 1)
    const aAgg3 = rt.addr(rcAggInner.value, 8)
    const aAgg4 = rt.addr(pAggErased, 1)
    assert.equal(aAgg1, aAgg2, `Rc<Agg> direct vs *const u8 mismatch (bv=${enableBv})`)
    assert.equal(aAgg1, aAgg3, `Rc<Agg> direct vs &*rc mismatch (bv=${enableBv})`)
    assert.equal(aAgg1, aAgg4, `Rc<Agg> direct vs *const () mismatch (bv=${enableBv})`)
    assert.equal((aAgg1 - rt.addr(rcAggBuf, 24)) >>> 0, 8)
    assert.equal(rt.ptr_eq(pAgg, pAggU8), true)
    assert.equal(rt.ptr_eq(pAgg, aAgg1), true)
    assert.equal(rt.ptr_eq(pAggU8, aAgg1), true)
    // Round-trip `Rc::from_raw` via `byte_sub(8)` + `unproject_field`.
    assert.equal(rt.unproject_field(rt.offset(pAggU8, -8, 1), ['value', 8, 8]), rcAggBuf)

    // Nested same-name/same-offset field (`ArcInner<Chunk>.data` at +16, size 352 vs
    // `Chunk.data` at +16, size 336): intermediate `byte_sub(16)` cast back to `*const Chunk`
    // must decline `unproject_field_or` via field-size check and pass the field-back record to
    // the outer `unproject_field` for `ArcInner<Chunk>`.
    const arcChunkBuf = rt.alloc(368, 16)
    const arcChunkInner = { strong: { _0: 1 }, weak: { _0: 1 }, data: { map: 0, data: [] } }
    rt._put(arcChunkBuf.$b, 0, arcChunkInner, true)
    const pChunk = rt.field_ptr(arcChunkBuf, 'data', 1, 16)
    const pChunkSub = rt.offset(rt.scale(pChunk, 352), -16, 1)
    const afterInnerCast = rt.unproject_field_or(pChunkSub, ['data', 16, 336], (q) => rt.unscale(q, 352))
    assert.notEqual(afterInnerCast, arcChunkBuf, `inner Chunk cast must not consume ArcInner field-back (bv=${enableBv})`)
    assert.equal(rt.unproject_field(afterInnerCast, ['data', 16, 352]), arcChunkBuf)

    // Primitive scalar `Rc<i32>` and 1-byte `Rc<u8>`:
    const rcPrimBuf = rt.alloc(16, 4)
    const rcPrimInner = { strong: { _0: 1 }, weak: { _0: 1 }, value: 123 }
    rt._put(rcPrimBuf.$b, 0, rcPrimInner, true)
    const pPrim = rt.field_ptr(rcPrimBuf, 'value', 0, 8)
    const pPrimU8 = enableBv ? rt.scale_scalar(pPrim, 4, 'i32', false) : rt.scale(pPrim, 4)
    assert.equal(rt.addr(pPrim, 4), rt.addr(pPrimU8, 1), `Rc<i32> direct vs *const u8 (bv=${enableBv})`)
    assert.equal((rt.addr(pPrim, 4) - rt.addr(rcPrimBuf, 16)) >>> 0, 8)
    assert.equal(rt.unproject_field(rt.offset(pPrimU8, -8, 1), ['value', 8, 4]), rcPrimBuf)

    const rcByteBuf = rt.alloc(12, 4)
    const rcByteInner = { strong: { _0: 1 }, weak: { _0: 1 }, value: 7 }
    rt._put(rcByteBuf.$b, 0, rcByteInner, true)
    const pByte = rt.field_ptr(rcByteBuf, 'value', 2, 8)
    assert.equal((rt.addr(pByte, 1) - rt.addr(rcByteBuf, 12)) >>> 0, 8)
    assert.equal(rt.unproject_field(rt.offset(pByte, -8, 1), ['value', 8, 1]), rcByteBuf)

    // 1c. Array element stride (`[S; 3]`, `[[u32; 3]; 4]`, `Vec<[u16; 4]>`) via `_track_elem` and `array_ref`.
    const structs = [{ a: 1, b: 2 }, { a: 3, b: 4 }, { a: 5, b: 6 }]
    const st0 = rt._track_elem(structs, 0, 16)
    const st1 = rt._track_elem(structs, 1, 16)
    const st2 = rt._track_elem(structs, 2, 16)
    assert.equal((rt.addr(st1, 16) - rt.addr(st0, 16)) >>> 0, 16)
    assert.equal((rt.addr(st2, 16) - rt.addr(st0, 16)) >>> 0, 32)
    assert.equal((rt.addr({ $b: st1, $o: 'b', $bo: 4 }, 4) - rt.addr({ $b: st0, $o: 'a', $bo: 0 }, 4)) >>> 0, 20)

    const mat = [new Uint32Array([1, 2, 3]), new Uint32Array([4, 5, 6]), new Uint32Array([7, 8, 9]), new Uint32Array([10, 11, 12])]
    const row0 = rt._track_elem(mat, 0, 12)
    const row1 = rt._track_elem(mat, 1, 12)
    assert.equal((rt.addr(row1, 12) - rt.addr(row0, 12)) >>> 0, 12)
    assert.equal((rt.addr({ $b: row1, $o: 2 }, 4) - rt.addr({ $b: row0, $o: 0 }, 4)) >>> 0, 20)

    // `array_ref` (used by `Vec<[u16; 4]>::iter()` / `get()`) tracks elements in `_boxes`.
    const nvec = { buf: [new Uint16Array([1, 2, 3, 4]), new Uint16Array([5, 6, 7, 8])], len: 2 }
    const v0 = rt.array_ref({ $b: nvec.buf, $o: 0 }, 4, 2)
    const v1 = rt.array_ref({ $b: nvec.buf, $o: 1 }, 4, 2)
    assert.equal((rt.addr(v1, 8) - rt.addr(v0, 8)) >>> 0, 8)

    // In-place growth on Tier-A `t_realloc_arr` and NativeVec `_grow_arr` releases old minted span so no collision occurs.
    const taBuf = { $b: [1, 2], $o: 0 }
    const taAddr0 = rt.addr(taBuf, 4)
    const other = [9, 9]
    const otherAddr = rt.addr({ $b: other, $o: 0 }, 4)
    rt.t_realloc_arr(taBuf, 1024)
    const taAddr1 = rt.addr(taBuf, 4)
    assert.notEqual(taAddr1, taAddr0)
    assert.ok(taAddr1 >= otherAddr + 16 || taAddr1 + 4096 <= otherAddr)

    const nvGrow = { buf: [1, 2], len: 2 }
    const nvAddr0 = rt.addr({ $b: nvGrow.buf, $o: 0 }, 4)
    const nvOther = [3, 4]
    const nvOtherAddr = rt.addr({ $b: nvOther, $o: 0 }, 4)
    rt.nv_reserve_arr(nvGrow, 2, 2048, 4, true, 100000)
    const nvAddr1 = rt.addr({ $b: nvGrow.buf, $o: 0 }, 4)
    assert.notEqual(nvAddr1, nvAddr0)
    assert.ok(nvAddr1 >= nvOtherAddr + 16 || nvAddr1 + 8192 <= nvOtherAddr)
  }

  // 1d. Large-span (>4 KiB) reuse, coalescing, and splitting: 10,000 x 1 MiB alloc/observe/free NEVER exhausts 32-bit space!
  const rt = runtime()
  const ONE_MIB = 1024 * 1024
  // First pin a live small block AFTER a 1 MiB block so `_addrNext` cannot simply rewind.
  const firstBig = rt.alloc(ONE_MIB, 1)
  const firstBigAddr = rt.addr(firstBig, 1)
  const pin = rt.alloc(64, 1)
  rt.addr(pin, 1)
  const highWater = rt._addrNext
  rt.dealloc(firstBig, ONE_MIB, 1)

  for (let i = 0; i < 10_000; i++) {
    const p = rt.alloc(ONE_MIB, 1)
    const a = rt.addr(p, 1)
    assert.equal(a, firstBigAddr, `iteration ${i} must reuse the freed 1 MiB span`)
    rt.dealloc(p, ONE_MIB, 1)
  }
  assert.equal(rt._addrNext, highWater, '10,000 1 MiB alloc/free cycles must not bump _addrNext')

  // Split 1 MiB into two 512 KiB allocations, free both in reverse order, coalesce back into 1 MiB.
  const halfA = rt.alloc(ONE_MIB / 2, 1)
  const halfB = rt.alloc(ONE_MIB / 2, 1)
  const aHalfA = rt.addr(halfA, 1)
  const aHalfB = rt.addr(halfB, 1)
  assert.equal(aHalfA, firstBigAddr)
  assert.equal(aHalfB, firstBigAddr + ONE_MIB / 2)
  rt.dealloc(halfB, ONE_MIB / 2, 1)
  rt.dealloc(halfA, ONE_MIB / 2, 1)
  const coalesced = rt.alloc(ONE_MIB, 1)
  assert.equal(rt.addr(coalesced, 1), firstBigAddr, 'adjacent freed halves must coalesce back into 1 MiB')
  rt.dealloc(coalesced, ONE_MIB, 1)
  rt.dealloc(pin, 64, 1)
})

test('scaled ZST-array field pointers keep exact aligned non-null addresses through unwindow_slice and erase', () => {
  for (const enableBv of [false, true]) {
    const rt = runtime()
    if (!enableBv) rt._bv = null

    const self = { len: 0, xs: undefined }
    const boxed = rt.box(self)
    const base = rt.addr(boxed, 4)
    const p = { $b: boxed.$b, $o: 4, $s: 4 }
    const sl = rt.unwindow_slice(p, 0)
    const erased = rt.erase(sl, 4, 'i32')

    assert.equal(rt.addr(erased, 1), base + 4, `enableBv=${enableBv}: address must equal base + 4`)
    assert.equal(rt.ptr_align_mask(erased, 1, 3), 0, `enableBv=${enableBv}: must remain 4-byte aligned`)
    assert.equal(rt.ptr_is_null(erased, 1), false, `enableBv=${enableBv}: must never appear null`)

    // Nested inside a parent struct tracked via _track_field preserves parent + inner + 4 offset.
    const inner = { len: 0, xs: undefined }
    const outer = { pad: 0, inner }
    rt._track_field(outer, 'inner', 8, 12)
    const outerBase = rt.addr(rt.box(outer), 12)
    const boxedForNested = [inner]
    rt._boxed.add(boxedForNested)
    const nestedSl = rt.unwindow_slice({ $b: boxedForNested, $o: 4, $s: 4 }, 0)
    const nestedErased = rt.erase(nestedSl, 4, 'i32')
    assert.equal(rt.addr(nestedErased, 1), outerBase + 12, `enableBv=${enableBv}: nested ZST field offset`)
    assert.equal(rt.ptr_is_null(nestedErased, 1), false)
  }
})

test('strict-provenance addr(p, size, 0) skips _live_addrs, lazily upgrades on expose, and never re-inserts freed blocks', () => {
  const rt = runtime()
  assert.equal(rt._need_live_addrs, true)
  assert.equal(rt._live_addrs, null)

  // 1. Strict-provenance non-heap addr(p, 4, 0) must not populate _live_addrs or WeakRefs.
  const stack = [10, 20, 30]
  const sa = rt.addr({ $b: stack, $o: 1 }, 4, 0)
  assert.ok(sa >= 4096)
  assert.equal(rt._live_addrs, null, 'strict-provenance addr must leave _live_addrs null')
  assert.equal(rt.resolve_addr(sa, 4), sa)

  // Subsequent expose-provenance addr(p, 4) lazily registers the live buffer.
  assert.equal(rt.addr({ $b: stack, $o: 1 }, 4), sa)
  assert.notEqual(rt._live_addrs, null)
  const sr = rt.resolve_addr(sa, 4)
  assert.equal(sr.$b, stack)
  assert.equal(sr.$o, 1)

  // 2. Heap block freed -> dangling addr(old, 1) must NEVER re-insert freed block into _live_addrs
  //    or poison a subsequent allocation that reuses the freed synthetic address.
  const h1 = rt.alloc(16, 4)
  const u1 = rt.unscale(h1, 4)
  u1.$b[0] = 111
  const a1 = rt.addr(u1, 4)
  rt.dealloc(u1, 16, 4)
  assert.equal(rt.addr(u1, 4), a1, 'dangling pointer preserves its old synthetic address')
  assert.equal(rt.resolve_addr(a1, 4), a1, 'dangling addr query must not re-insert freed block into _live_addrs')

  const h2 = rt.alloc(16, 4)
  const u2 = rt.unscale(h2, 4)
  u2.$b[0] = 222
  assert.equal(rt.addr(u2, 4), a1, 'new heap block reuses freed granule')
  const r2 = rt.resolve_addr(a1, 4)
  assert.equal(r2.$b, u2.$b, 'resolve_addr must return the new live block, never the freed block')
  assert.equal(r2.$b[0], 222)
  rt.dealloc(u2, 16, 4)

  // 3. Heap block minted with expose === 0 then freed before expose must not resurrect on dangling addr.
  const h3 = rt.alloc(16, 4)
  const u3 = rt.unscale(h3, 4)
  const a3 = rt.addr(u3, 4, 0)
  assert.equal(a3, a1)
  rt.dealloc(u3, 16, 4)
  assert.equal(rt.addr(u3, 4), a3)
  assert.equal(rt.resolve_addr(a3, 4), a3, 'freed unexposed block must not resurrect into _live_addrs')
})

test('empty and ZST array unsizing preserves ptr_eq, addr, ptr_align_mask, and provenance checks', () => {
  for (const enableBv of [false, true]) {
    const rt = runtime()
    if (enableBv) void rt._bv_enable

    // 1. Stack ZST (`undefined`) -> fat slice via slice_from_parts & unwindow_slice keeps _zst_addr.
    for (const [sl, wantLen] of [
      [rt.slice_from_parts(undefined, 0), 0],
      [rt.slice_from_parts(undefined, 3), 3],
      [rt.unwindow_slice(undefined, 0), 0],
      [rt.unwindow_slice(undefined, 3), 3],
    ]) {
      assert.equal(sl.$l, wantLen, `enableBv=${enableBv}: slice length`)
      assert.equal(rt.addr(sl, 4), rt._zst_addr, `enableBv=${enableBv}: addr matches _zst_addr`)
      assert.equal(rt.addr(sl, 0), rt._zst_addr, `enableBv=${enableBv}: ZST addr matches _zst_addr`)
      assert.equal(rt.ptr_eq(undefined, sl), true, `enableBv=${enableBv}: ptr_eq(undefined, sl)`)
      assert.equal(rt.ptr_eq(sl, undefined), true, `enableBv=${enableBv}: ptr_eq(sl, undefined)`)
      assert.equal(rt.ptr_eq(rt._zst_addr, sl), true, `enableBv=${enableBv}: ptr_eq(_zst_addr, sl)`)
      assert.equal(rt.ptr_align_mask(sl, 4, 15), 0, `enableBv=${enableBv}: _zst_addr is aligned`)
      assert.equal(rt.ptr_is_null(sl, 4), false, `enableBv=${enableBv}: non-null`)
    }

    // 2. Null pointer -> fat slice preserves null address 0.
    for (const sl of [rt.slice_from_parts(null, 0), rt.unwindow_slice(null, 0)]) {
      assert.equal(sl.$l, 0)
      assert.equal(rt.addr(sl, 4), 0)
      assert.equal(rt.ptr_eq(null, sl), true)
      assert.equal(rt.ptr_eq(0, sl), true)
      assert.equal(rt.ptr_is_null(sl, 4), true)
    }

    // 3. Bare empty array & ZST-array field slot keep exact identity and byte offset.
    const bare = []
    const bareSl = rt.slice_from_parts(bare, 0)
    assert.equal(bareSl.$b, bare)
    assert.equal(rt.ptr_eq(bare, bareSl), true)
    assert.equal(rt.addr(bareSl, 4), rt.addr(bare, 4))

    const obj = { pad: 1, z: undefined }
    const base = rt.addr(rt.box(obj), 8)
    const fieldPtr = { $b: obj, $o: 'z', $f: 1, $bo: 4 }
    const fieldSl = rt.slice_from_parts(fieldPtr, 3)
    assert.equal(fieldSl.$l, 3)
    assert.equal(rt.ptr_eq(fieldPtr, fieldSl), true, `enableBv=${enableBv}: ZST field ptr_eq`)
    assert.equal(rt.addr(fieldSl, 0), base + 4, `enableBv=${enableBv}: ZST field addr`)

    // 4. RcInner-like cell with $tp sentinel preserves $tp across slice_from_parts.
    const sentinel = []
    const cell = { $rc: 1, $v: undefined, $tp: sentinel }
    const rcSl = rt.slice_from_parts({ $b: cell, $o: '$v' }, 3)
    assert.equal(rcSl.$b, sentinel)
    assert.equal(rcSl.$l, 3)

    // 5. Poisoned provenance-less pointer still aborts in _named / addr / ptr_eq.
    assert.throws(() => rt.addr({ $b: undefined, $o: NaN }, 1), /no provenance/)
    assert.throws(() => rt.ptr_eq({ $b: undefined, $o: NaN }, 0), /no provenance/)

    // 6. Scaled non-scalar pointer: ZST/empty slice (`byte = 0` or `len === 0`) preserves `$s`
    //    (so unscale/thin/offset_from and subsequent non-empty byte-slice aborts stay sound),
    //    while ordinary byte/untyped slice_from_parts(scaled, len > 0) still rejects!
    const rec = { head: 9 }
    const scaled = { $b: [rec], $o: 4, $s: 4 }
    rt._boxed.add(scaled.$b)
    const zstScaled = rt.slice_from_parts(scaled, 11, 0)
    assert.equal(zstScaled.$l, 11)
    assert.equal(zstScaled.$o, 4)
    assert.equal(zstScaled.$s, 4)
    assert.equal(rt.ptr_eq(scaled, zstScaled), true, `enableBv=${enableBv}: scaled ZST slice ptr_eq`)
    assert.equal(rt.addr(zstScaled, 0), rt.addr(scaled, 0), `enableBv=${enableBv}: scaled ZST slice addr`)
    assert.throws(() => rt.slice_from_parts(zstScaled, 1, 1), /cannot view 4-byte non-scalar/)
    assert.throws(() => rt.slice_from_parts(scaled, 1), /cannot view 4-byte non-scalar/)
    assert.throws(() => rt.slice_from_parts(scaled, 1, 1), /cannot view 4-byte non-scalar/)
    // Erased pointer preserves `$es` through slice_from_parts(..., 0) and sfp(..., 0).
    const u64s = [10, 20]
    const erased = { $b: u64s, $o: 1, $es: 8 }
    const zErased = rt.slice_from_parts(erased, 5, 0)
    assert.equal(rt.addr(zErased, 0), rt.addr(erased, 0), `enableBv=${enableBv}: erased ZST slice preserves $es`)
    assert.equal(rt.addr(rt.sfp(erased, 0), 4), rt.addr(erased, 4), `enableBv=${enableBv}: sfp preserves $es`)

    // 7. unwindow_slice on string/numeric field slots produces numeric $o: 0 so offset(0) keeps identity.
    const emptyField = { $b: obj, $o: 'empty', $f: 1, $bo: 4 }
    const emptySl = rt.unwindow_slice(emptyField, 0)
    assert.equal(typeof emptySl.$o, 'number', `enableBv=${enableBv}: unwindow_slice must yield numeric $o`)
    const off0 = rt.offset(emptySl, 0, 4)
    assert.equal(rt.ptr_eq(emptyField, emptySl), true)
    assert.equal(rt.ptr_eq(emptySl, off0), true, `enableBv=${enableBv}: offset(0) must keep ptr_eq (no "empty0")`)

    // 8. Numeric tuple field slots keep +4 byte offset in both slice_from_parts and sfp.
    const tup = [9, undefined]
    const tupBase = rt.addr(rt.box(tup), 8)
    const tupField = { $b: tup, $o: 1, $f: 1, $bo: 4 }
    for (const tupSl of [rt.slice_from_parts(tupField, 3, 0), rt.sfp(tupField, 3)]) {
      assert.equal(tupSl.$l, 3)
      assert.equal(rt.addr(tupSl, 0), tupBase + 4, `enableBv=${enableBv}: tuple ZST field keeps +4 offset`)
      assert.equal(rt.ptr_eq(tupField, tupSl), true)
    }

    // 9. Bare dangling & field-view buffers match in ptr_eq / addr, and thin(undefined, 4) === _zst_addr.
    const stackSl = rt.slice_from_parts(undefined, 3, 0)
    assert.equal(rt.ptr_eq(undefined, stackSl.$b), true)
    assert.equal(rt.addr(stackSl.$b, 0), rt._zst_addr)
    const d8Sl = rt.slice_from_parts(8, 4, 0)
    assert.equal(rt.ptr_eq(8, d8Sl.$b), true)
    assert.equal(rt.addr(d8Sl.$b, 0), 8)
    assert.equal(rt.ptr_eq(fieldPtr, fieldSl.$b), true)
    assert.equal(rt.addr(fieldSl.$b, 0), base + 4)
    assert.equal(rt.thin(undefined, 4), rt._zst_addr)

    // 10. unref on a _track_field-tracked indirect value wraps in _field_view so dyn_from_raw recovers parent.
    const innerVal = { _0: 5 }
    const rcInner = { strong: 1, weak: 1, value: innerVal }
    const parentSlot = rt.box(rcInner)
    rt._track_field(rcInner, 'value', 8, undefined, parentSlot)
    const unrefd = rt.unref(innerVal)
    assert.equal(typeof unrefd.$o, 'number')
    const recovered = rt.dyn_from_raw({ $b: unrefd.$b, $o: unrefd.$o - 8 }, [null, 4, 4])
    assert.equal(recovered.$p, parentSlot)

    // 11. Non-ZST empty slice over a scaled non-zero byte offset (`unwindow_slice({ $b: [9], $o: 4, $s: 4 }, 0)`)
    //     materializes a `$o: 0` field view so compiler-inlined `{ $b: e.$b, $o: e.$o, $l: 0 }` + `erase`
    //     (e.g. `f_empty.split_at(0)` in `release-fast`) preserves the +4 byte offset, AND unscaling a
    //     scaled byte offset directly preserves `$es` across `addr(..., 16)`, `ptr_eq`, and `offset`.
    const headBox = [9]
    const headBase = rt.addr({ $b: headBox, $o: 0 }, 4)
    const emptyTailScaled = { $b: headBox, $o: 4, $s: 4 }
    const emptyNonZst = rt.unwindow_slice(emptyTailScaled, 0)
    assert.equal(emptyNonZst.$o, 0, `enableBv=${enableBv}: empty non-ZST scaled slice uses $o: 0 field view`)
    assert.equal(emptyNonZst.$s, undefined, `enableBv=${enableBv}: empty non-ZST scaled slice drops $s`)
    const splitTail = rt.erase({ $b: emptyNonZst.$b, $o: emptyNonZst.$o, $l: 0 }, 4, 'u32')
    assert.equal(rt.ptr_eq(emptyTailScaled, splitTail), true, `enableBv=${enableBv}: split_at(0) tail ptr_eq`)
    assert.equal(rt.addr(splitTail, 16), headBase + 4, `enableBv=${enableBv}: split_at(0) tail addr +4`)
    const unscaled = rt.unscale_scalar(emptyTailScaled, 4, undefined, 'u32')
    assert.equal(unscaled.$es, 4, `enableBv=${enableBv}: non-zero unscale must preserve $es`)
    assert.equal(rt.addr(unscaled, 16), headBase + 4, `enableBv=${enableBv}: unscaled addr matches +4`)
    assert.equal(rt.ptr_eq(emptyTailScaled, unscaled), true, `enableBv=${enableBv}: unscaled ptr_eq`)
    const unscaledOff0 = rt.offset(unscaled, 0, 4)
    assert.equal(unscaledOff0.$es, 4, `enableBv=${enableBv}: offset(0) preserves $es`)
    assert.equal(rt.addr(unscaledOff0, 16), headBase + 4, `enableBv=${enableBv}: offset(0) addr matches +4`)
  }
})

test('runtime regressions: unref heap TypedArray, cb_disposable reentrant dispose, alloc/reserve ceiling, chunk_slice elemSize, pod_window_slot realloc', () => {
  const rt = runtime()
  void rt._bv_enable

  // b1: unref on a live heap-block TypedArray returned directly by array_ref/_element_view
  const p = rt.t_alloc_ta_blk(2, 5, 'i32')
  const blk = p.$b
  assert.equal(ArrayBuffer.isView(blk), true)
  assert.equal(blk.constructor.name, 'Int32Array')
  blk[0] = 11
  blk[1] = 22
  const view = rt.array_ref(p, 2, 4)
  assert.equal(view, blk, 'full-block element view returns heap TypedArray directly')
  const unrefd = rt.unref(view)
  assert.equal(unrefd.$b, blk)
  assert.equal(unrefd.$o, 0)
  assert.equal(unrefd.$w, 2)
  rt.dealloc(unrefd, 8, 4)

  // i1: cb_disposable defers drop when dispose() is invoked re-entrantly while busy
  let dropped = 0
  let seenInside = 0
  const disp = rt.cb_disposable(
    () => {
      seenInside += 1
      disp.dispose()
      assert.equal(dropped, 0, 'drop must be deferred until active invocation finishes')
    },
    () => { dropped += 1 },
  )
  disp()
  assert.equal(seenInside, 1)
  assert.equal(dropped, 1, 'deferred drop must run immediately on callback unwind')

  // t1: oversized allocations fail gracefully with 0 / false instead of throwing raw RangeError
  assert.equal(rt.alloc(0x2000001, 1), 0)
  assert.equal(rt.alloc_zeroed(Number.MAX_SAFE_INTEGER, 1), 0)
  assert.equal(rt.t_alloc_arr_blk(0x2000001, 8, 8, undefined, false, undefined), 0)
  assert.equal(rt.nv_try_reserve_arr({ buf: [], len: 0 }, 0, 0x2000001, 4, true, 0x7fffffff), false)
  const small = rt.alloc(4, 1)
  small.$b[0] = 42
  assert.equal(rt.realloc(small, 4, 1, 0x2000001), 0)
  assert.equal(small.$b[0], 42, 'failed realloc must leave existing allocation intact')
  rt.dealloc(small, 4, 1)

  // a1: chunk_slice unwraps byte-scaled pointers using explicit elemSize
  const arr = [10, 20, 30, 40]
  const scaled = { $b: arr, $o: 4, $s: 4 }
  const chunk = rt.chunk_slice(scaled, 1, 2, 4)
  assert.equal(chunk.$l, 1)
  assert.equal(chunk.$b[chunk.$o][0], 20)
  assert.equal(chunk.$b[chunk.$o][1], 30)

  // n1: pod_window_slot + pod_byte_view + pod_unbyte_view roundtrip preserves $w and elements
  const dag = [0, ['a', 0, 4, 2]]
  const flat = rt.t_alloc_ta_blk(4, 4, 'u32')
  flat.$b[0] = 101
  flat.$b[1] = 202
  flat.$b[2] = 303
  flat.$b[3] = 404
  const win = rt.pod_window_slot(flat, 2)
  assert.equal(win.$w, 2)
  const bv = rt.pod_byte_view(win, 8, dag, false)
  const back = rt.pod_unbyte_view(bv, 8, dag)
  assert.equal(back.$w, 2, 'pod_byte_view -> pod_unbyte_view roundtrip must preserve $w')
  assert.equal(back.$b[back.$o], 101)
  assert.equal(back.$b[back.$o + 1], 202)
  rt.dealloc(flat, 16, 4)

  // n1/n2 (taffy): offset on $es pointer with size !== p.$es preserves low-bit tag flags
  const taggedArr = [{ v: 1 }, { v: 2 }]
  const erased = rt.erase({ $b: taggedArr, $o: 0 }, 8)
  const tagged = rt.offset(erased, 1, 1)
  const untagged = rt.offset(tagged, -1, 1)
  assert.equal(rt.addr(tagged, 1) - rt.addr(erased, 1), 1, 'byte offset on $es pointer must advance by 1 byte')
  assert.equal(rt.addr(untagged, 1), rt.addr(erased, 1), 'round-tripping tagged $es offset must restore exact address')

  // a4/k1/k5: overwrite refuses in-place array mutation when lengths differ
  const oldArr = [10, 20, 30]
  const newArr = [99]
  const holder = { a: oldArr }
  rt._track_field(holder, 'a', 0)
  rt.overwrite(holder, { a: newArr })
  assert.equal(holder.a, newArr, 'different-length arrays must be replaced, not overwritten in place')
  assert.deepEqual(oldArr, [10, 20, 30], 'moved-out array must stay untouched')

  // k2: slice_from_parts preserves $w on windowed array pointers
  const winBuf = new Uint8Array([1, 2, 3, 4, 5, 6])
  const winPtr = { $b: winBuf, $o: 0, $w: 3 }
  const winSlice = rt.slice_from_parts(winPtr, 2)
  assert.equal(winSlice.$w, 3, 'slice_from_parts must preserve $w on windowed pointers')

  // k4: _bind_pod_unbyte_pbv rebinds block.pbv when a reused heap block changes POD layout
  const blkPtr = rt.alloc(4, 2)
  const dagA = [0, ['s', [], [0, 'a', 0, 1], [1, 'b', 0, 1]]]
  const dagB = [0, ['s', [], [0, 'x', 0, 1], [1, 'y', 0, 1]]]
  const viewA = rt.pod_unbyte_view(blkPtr, 2, dagA)
  viewA.$b[0] = { a: 0x11, b: 0x22 }
  // Force block.pbv to bind to dagA, then reuse the same block with dagB
  const bytesA = rt.pod_byte_view(viewA, 2, dagA, false)
  assert.equal(bytesA.$b[bytesA.$o], 0x11)
  const viewB = rt.pod_unbyte_view(blkPtr, 2, dagB)
  viewB.$b[0] = { x: 0x33, y: 0x44 }
  const bytesB = rt.pod_byte_view(viewB, 2, dagB, false)
  assert.equal(bytesB.$b[bytesB.$o], 0x33, 'reused block must rebind block.pbv to the new POD DAG')
  assert.equal(bytesB.$b[bytesB.$o + 1], 0x44)
  rt.dealloc(blkPtr, 4, 2)

  // d1/d2/d3: tail_slice_raw with explicit bo=0 and es tracks dynamic ps without _addr_resolve recursion
  const onlyTail = { items: [{ a: 1, b: 2 }, { a: 3, b: 4 }] }
  const rawOnly = { $p: { $b: [onlyTail], $o: 0 }, $m: 2 }
  const tailSl = rt.tail_slice_raw(rawOnly, 'items', 0, 8)
  const a0 = rt.addr({ $b: tailSl.$b, $o: 0 }, 8)
  const a1 = rt.addr({ $b: tailSl.$b, $o: 1 }, 8)
  assert.equal(a1 - a0, 8, 'tail_slice_raw with bo=0 must resolve distinct element addresses without recursion')
})
