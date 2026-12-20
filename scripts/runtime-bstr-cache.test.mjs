// Runtime tests for `06_utf8_bstr.js` long-string `_bsub_*` cache promotion/retention
// (equal-length wrap-around, descending-length synchronous parses, nested parent+child
// interleaving, and nested section slicing) and `07_num_fmt_parse.js` split float parts
// helpers (`mires_fmt_f64_parts` / `mires_fmt_f32_parts` parity with `mires_fmt_float_parts`).
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import vm from 'node:vm'

const manifestUrl = new URL('../runtime/shim/manifest.json', import.meta.url)
const manifest = JSON.parse(await readFile(manifestUrl, 'utf8'))
const parts = await Promise.all(
  manifest.map((name) => readFile(new URL(`../runtime/shim/${name}`, import.meta.url), 'utf8')),
)
const assembledSource = parts.join('')

function createRuntime({ polluteProto = false, withBuffer = true } = {}) {
  const jobs = []
  const globals = {
    TextEncoder,
    TextDecoder,
    Uint8Array,
    Uint32Array,
    DataView,
    ArrayBuffer,
    queueMicrotask: (job) => jobs.push(job),
  }
  if (withBuffer) globals.Buffer = Buffer
  const context = vm.createContext(globals)
  if (polluteProto) {
    vm.runInContext(
      'Object.prototype.x = 123; Object.prototype[0] = 999; Object.prototype.length = 777;',
      context,
    )
  }
  vm.runInContext(assembledSource, context)
  const rt = context.__rt
  return {
    rt,
    jobs,
    unwind: () => {
      while (jobs.length) jobs.shift()()
    },
  }
}

function spyMapGet(rt) {
  const map = rt._bstr_memo.map
  const origGet = map.get.bind(map)
  let total = 0
  const perKey = new Map()
  map.get = (k) => {
    total += 1
    perKey.set(k, (perKey.get(k) || 0) + 1)
    return origGet(k)
  }
  return {
    get total() {
      return total
    },
    countFor(k) {
      return perKey.get(k) || 0
    },
    reset() {
      total = 0
      perKey.clear()
    },
  }
}

function makeDoc(len, seed) {
  const chars = new Array(len)
  let x = (seed + 1) >>> 0
  for (let i = 0; i < len; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0
    chars[i] = 33 + (x % 90)
  }
  return String.fromCharCode(...chars)
}

function failSlice() {
  throw new Error('unexpected slice boundary error')
}

test('rotating equal-length documents across wrap-around avoids memo.map.get thrashing (Bug 1)', () => {
  for (const polluteProto of [false, true]) {
    const { rt, unwind } = createRuntime({ polluteProto })
    const spy = spyMapGet(rt)
    const numDocs = 12
    const docLen = 50000
    const slicesPerDoc = 400
    const docs = Array.from({ length: numDocs }, (_, i) => makeDoc(docLen, i * 37 + 1))

    // Cycle 1: cold fill (each doc enters memo.map once, zero map.get during slicing).
    const records = []
    for (let d = 0; d < numDocs; d++) {
      const doc = docs[d]
      const rec = rt.bstr_bytes(doc)
      records.push(rec)
      const beforeSlices = spy.total
      for (let i = 0; i < slicesPerDoc; i++) {
        const off = i * 120
        const sub = rt.bstr_slice(doc, off, off + 100)
        const subRec = rt.bstr_bytes(sub)
        assert.equal(subRec.$b, rec.$b)
        assert.equal(subRec.$o, off)
        assert.equal(subRec.$l, 100)
      }
      assert.equal(spy.total, beforeSlices, `cycle 1 doc ${d} must not hit memo.map during slicing`)
    }

    // Cycles 2 and 3: warm wrap-around across all 12 equal-length docs without microtask flush.
    // Every doc hits memo.map ONCE in bstr_bytes(doc), promotes to _bsub_k0, and performs
    // ZERO memo.map.get calls across all 400 slices!
    spy.reset()
    for (let cycle = 0; cycle < 2; cycle++) {
      for (let d = 0; d < numDocs; d++) {
        const doc = docs[d]
        const rec = rt.bstr_bytes(doc)
        assert.equal(rec, records[d])
        const beforeSlices = spy.total
        for (let i = 0; i < slicesPerDoc; i++) {
          const off = i * 120 + (i % 7)
          const sub = rt.bstr_sub(doc, off, off + 96, failSlice)
          const subRec = rt.bstr_bytes(sub)
          assert.equal(subRec.$b, rec.$b)
          assert.equal(subRec.$o, off)
          assert.equal(subRec.$l, 96)
        }
        assert.equal(
          spy.total,
          beforeSlices,
          `warm cycle ${cycle + 2} doc ${d} regressed into memo.map lookups during slicing`,
        )
      }
    }
    assert.equal(spy.total, numDocs * 2, 'exactly one memo.map.get per warm document switch')

    unwind()
    assert.equal(rt._bsub_prop, null)
  }
})

test('synchronous longer-then-shorter parses without microtask flush avoid memo.map.get thrashing (Bug 2)', () => {
  for (const polluteProto of [false, true]) {
    const { rt, unwind } = createRuntime({ polluteProto })
    const spy = spyMapGet(rt)
    const lengths = [51788, 45665, 31200, 14500]
    const docs = lengths.map((len, idx) => makeDoc(len, 1000 + idx * 91))
    const recs = []

    // Pass 1 (cold) + Pass 2 (warm): strictly descending lengths, zero microtask flushes.
    for (let pass = 0; pass < 2; pass++) {
      spy.reset()
      for (let d = 0; d < docs.length; d++) {
        const doc = docs[d]
        const rec = rt.bstr_bytes(doc)
        if (pass === 0) recs.push(rec)
        else assert.equal(rec, recs[d])
        const beforeSlices = spy.total
        for (let i = 0; i < 400; i++) {
          const off = i * 32
          const sub = rt.bstr_get(doc, off, off + 128)
          const subRec = rt.bstr_bytes(sub)
          assert.equal(subRec.$b, rec.$b)
          assert.equal(subRec.$o, off)
          assert.equal(subRec.$l, 128)
        }
        assert.equal(
          spy.total,
          beforeSlices,
          `pass ${pass + 1} descending doc len=${doc.length} must do zero memo.map.get during slicing`,
        )
      }
      // First doc on pass 0 sees memo.map.size === 0 (skips map.get); remaining 3 check map.get once.
      const expectedGets = pass === 0 ? docs.length - 1 : docs.length
      assert.equal(spy.total, expectedGets)
    }

    // Even if a shorter doc is evicted from _bsub_k0..k5 before its first slice,
    // the first slice recovers via ONE memo.map.get and promotes it to _bsub_k0.
    const targetDoc = docs[2]
    const targetRec = recs[2]
    // Churn 8 unrelated long strings so targetDoc is evicted from the 6-slot _bsub cache.
    for (let i = 0; i < 8; i++) rt.bstr_bytes(makeDoc(200, 5000 + i))
    spy.reset()
    for (let i = 0; i < 200; i++) {
      const off = i * 40
      const sub = rt.bstr_slice(targetDoc, off, off + 100)
      const subRec = rt.bstr_bytes(sub)
      assert.equal(subRec.$b, targetRec.$b)
      assert.equal(subRec.$o, off)
    }
    assert.equal(spy.countFor(targetDoc), 1, 'evicted parent promotes on first memo.map hit')

    unwind()
    assert.equal(rt._bsub_prop, null)
  }
})

test('nested root + mid-parse owned paragraph interleaving preserves root with zero Map.get', () => {
  const { rt, unwind } = createRuntime()
  const spy = spyMapGet(rt)
  const root = makeDoc(50000, 42)
  const rootRec = rt.bstr_bytes(root)

  // Case A: unsliced 200B owned paragraphs interleaved with root slices.
  spy.reset()
  for (let p = 0; p < 50; p++) {
    const para = makeDoc(200, 2000 + p)
    const paraRec = rt.bstr_bytes(para)
    assert.equal(paraRec.$l, 200)
    assert.equal(rt.bstr_bytes(para), paraRec)

    for (let j = 0; j < 4; j++) {
      const off = p * 800 + j * 150
      const sub = rt.bstr_slice(root, off, off + 120)
      const subRec = rt.bstr_bytes(sub)
      assert.equal(subRec.$b, rootRec.$b)
      assert.equal(subRec.$o, off)
    }
  }
  assert.equal(spy.countFor(root), 0, 'root must stay pinned across unsliced mid-parse owned strings')

  // Case B: sliced 300B owned paragraphs (20 long slices each) interleaved with root slices.
  spy.reset()
  for (let p = 0; p < 30; p++) {
    const para = makeDoc(300, 3000 + p)
    const paraRec = rt.bstr_bytes(para)
    const beforeParaSlices = spy.total
    for (let k = 0; k < 20; k++) {
      const ps = rt.bstr_slice(para, k * 5, k * 5 + 90)
      const psRec = rt.bstr_bytes(ps)
      assert.equal(psRec.$b, paraRec.$b)
      assert.equal(psRec.$o, k * 5)
    }
    assert.equal(spy.total, beforeParaSlices, 'zero memo.map.get while slicing owned paragraph')

    // Resume slicing root immediately after 20 long slices of para.
    const beforeRootSlices = spy.total
    for (let j = 0; j < 4; j++) {
      const off = p * 1000 + j * 150
      const rs = rt.bstr_slice(root, off, off + 110)
      const rsRec = rt.bstr_bytes(rs)
      assert.equal(rsRec.$b, rootRec.$b)
      assert.equal(rsRec.$o, off)
    }
    assert.equal(spy.total, beforeRootSlices, 'root must survive 20 child slices of para in 2nd parent slot')
  }
  assert.equal(spy.countFor(root), 0)

  unwind()
})

test('nested child section slicing preserves both root and section with zero dropped propagations', () => {
  const { rt, unwind } = createRuntime()
  const spy = spyMapGet(rt)
  const root = makeDoc(50000, 777)
  const rootRec = rt.bstr_bytes(root)
  spy.reset()

  for (let s = 0; s < 10; s++) {
    const secOff = s * 4500
    const sec = rt.bstr_sub(root, secOff, secOff + 4000, failSlice)
    // Slice child section 50 times into long (>64B) chunks — section is NOT in memo.map,
    // so it must promote into the 2-slot parent tier without evicting root!
    for (let c = 0; c < 50; c++) {
      const chunkOff = c * 70
      const chunk = rt.bstr_slice(sec, chunkOff, chunkOff + 90)
      const chunkRec = rt.bstr_bytes(chunk)
      assert.equal(chunkRec.$b, rootRec.$b, `sec ${s} chunk ${c} must share root Uint8Array`)
      assert.equal(chunkRec.$o, secOff + chunkOff)
      assert.equal(chunkRec.$l, 90)
    }
  }
  assert.equal(spy.total, 0, 'nested root -> section -> chunks slicing must hit zero memo.map.get')

  // Verify 4 consecutive long child slices all remain simultaneously cached alongside root.
  const l1 = rt.bstr_sub_from(root, 10, failSlice)
  const l2 = rt.bstr_sub_from(root, 20, failSlice)
  const l3 = rt.bstr_sub_from(root, 30, failSlice)
  const l4 = rt.bstr_sub_from(root, 40, failSlice)
  for (const [sub, off] of [[l1, 10], [l2, 20], [l3, 30], [l4, 40]]) {
    const rec = rt.bstr_bytes(sub)
    assert.equal(rec.$b, rootRec.$b)
    assert.equal(rec.$o, off)
  }
  assert.equal(spy.total, 0)

  unwind()
  assert.equal(rt._bsub_prop, null)
})

test('slicing an unmemoized long string before bstr_bytes avoids repeated memo.map.get misses', () => {
  for (const polluteProto of [false, true]) {
    const { rt, unwind } = createRuntime({ polluteProto })
    const spy = spyMapGet(rt)

    // 1) When memo.map only holds short strings (<= 64 B), _bsub_long_memo is false:
    //    50 slices of an unmemoized 50 KB string must trigger ZERO memo.map.get calls!
    rt.bstr_bytes('short-header-token')
    rt.bstr_bytes('another-short-token')
    assert.notEqual(rt._bsub_prop, null)
    const docA = makeDoc(50000, 9001)
    spy.reset()
    for (let i = 0; i < 50; i++) {
      const sub = rt.bstr_slice(docA, i * 200, i * 200 + 120)
      assert.equal(sub.length, 120)
    }
    assert.equal(
      spy.countFor(docA),
      0,
      'short-only memo.map must cause 0 map.get lookups when slicing an unmemoized long string',
    )

    // 2a) When memo.map holds only shorter long strings (1024 B), slicing a 50 KB string skips
    //     memo.map.get completely because sn > _bsub_max_len (0 map.get lookups).
    const otherShortLong = makeDoc(1024, 9002)
    rt.bstr_bytes(otherShortLong)
    const docLonger = makeDoc(50000, 9012)
    spy.reset()
    for (let i = 0; i < 40; i++) {
      const sub = rt.bstr_slice(docLonger, i * 200, i * 200 + 150)
      assert.equal(sub.length, 150)
    }
    assert.equal(
      spy.countFor(docLonger),
      0,
      'string longer than _bsub_max_len must incur 0 memo.map.get lookups',
    )

    // 2b) Once a >=50 KB string enters memo.map (_bsub_max_len >= 50000), slicing a different
    //     unmemoized 50 KB string 60 times — EVEN interleaved with unmemoized 66 B strings —
    //     must incur AT MOST 1 memo.map.get miss thanks to the length-sticky _bsub_miss0 slot.
    const otherHuge = makeDoc(52000, 9009)
    rt.bstr_bytes(otherHuge)
    const docB = makeDoc(50000, 9003)
    spy.reset()
    for (let i = 0; i < 60; i++) {
      const sub = rt.bstr_slice(docB, i * 200, i * 200 + 150)
      assert.equal(sub.length, 150)
      // Interleave unmemoized 66 B (> 64 B) slices that miss memo.map; must NOT evict _bsub_miss0!
      const smallUnmemo = makeDoc(66, 9500 + i)
      rt.bstr_slice(smallUnmemo, 2, 40)
      if (i === 15) {
        rt.bstr_bytes(makeDoc(200, 9100))
      }
    }
    assert.equal(
      spy.countFor(docB),
      1,
      'unmemoized 50 KB string interleaved with 66 B misses must miss memo.map at most once',
    )

    // 3) Calling bstr_bytes(docB) subsequently skips the redundant memo.map.get(docB),
    //    clears _bsub_miss0, and allows all subsequent slices of docB to propagate properly!
    const docBRec = rt.bstr_bytes(docB)
    assert.equal(
      spy.countFor(docB),
      1,
      'bstr_bytes(docB) right after _bsub_miss0 hit skips redundant memo.map.get',
    )
    for (let i = 0; i < 20; i++) {
      const off = i * 300
      const sub = rt.bstr_slice(docB, off, off + 100)
      const subRec = rt.bstr_bytes(sub)
      assert.equal(subRec.$b, docBRec.$b)
      assert.equal(subRec.$o, off)
      assert.equal(subRec.$l, 100)
    }

    // 4) Verify _bsub_miss was genuinely cleared: even if 8 equal-length long strings evict docB
    //    from _bsub_k0..k5 while docB stays in memo.map, slicing docB recovers from memo.map
    //    and propagates!
    for (let i = 0; i < 8; i++) rt.bstr_bytes(makeDoc(50000, 9200 + i))
    spy.reset()
    const recoveredSub = rt.bstr_slice(docB, 1234, 1434)
    const recoveredRec = rt.bstr_bytes(recoveredSub)
    assert.equal(recoveredRec.$b, docBRec.$b)
    assert.equal(recoveredRec.$o, 1234)
    assert.equal(recoveredRec.$l, 200)
    assert.equal(spy.countFor(docB), 1)

    // 5) Microtask unwind resets _bsub_miss and _bsub_long_memo cleanly.
    unwind()
    assert.equal(rt._bsub_prop, null)
    rt.bstr_bytes('short-after-unwind')
    const docC = makeDoc(50000, 9004)
    spy.reset()
    for (let i = 0; i < 30; i++) rt.bstr_slice(docC, i * 100, i * 100 + 80)
    assert.equal(spy.countFor(docC), 0, '_bsub_long_memo must reset after microtask unwind')
    unwind()
  }
})

function runFloatParts(fn, args, outOff = 0, metaOff = 0) {
  const obuf = new Uint8Array(outOff + 800)
  const mbuf = new Uint32Array(metaOff + 10)
  obuf.fill(0xaa)
  mbuf.fill(0xdeadbeef)
  fn(...args, { $b: obuf, $o: outOff }, { $b: mbuf, $o: metaOff })
  const signCode = mbuf[metaOff]
  const nparts = mbuf[metaOff + 1]
  const parts = []
  for (let i = 0; i < nparts; i++) {
    const kind = mbuf[metaOff + 2 + i * 2]
    const arg = mbuf[metaOff + 3 + i * 2]
    if (kind === 0) {
      const start = arg >> 16
      const len = arg & 0xffff
      let text = ''
      for (let j = 0; j < len; j++) text += String.fromCharCode(obuf[outOff + start + j])
      parts.push({ kind: 'copy', text })
    } else {
      parts.push({ kind: 'zero', count: arg })
    }
  }
  const sign = signCode === 1 ? '-' : signCode === 2 ? '+' : ''
  const rendered =
    sign + parts.map((p) => (p.kind === 'copy' ? p.text : '0'.repeat(p.count))).join('')
  return { signCode, nparts, parts, rendered }
}

test('mires_fmt_f64_parts and mires_fmt_f32_parts match mires_fmt_float_parts across all modes and edge values', () => {
  const f64Vals = [
    0,
    -0,
    NaN,
    Infinity,
    -Infinity,
    1,
    -1,
    0.1,
    0.2,
    0.3,
    -0.5,
    1.25,
    2.5,
    3.141592653589793,
    1e-7,
    1e23,
    1e-308,
    2.225073858507201e-308,
    5e-324,
    1.7976931348623157e308,
    9007199254740991,
    0.14285714285714285,
  ]
  const f32Vals = [
    0,
    -0,
    NaN,
    Infinity,
    -Infinity,
    1,
    -1,
    Math.fround(0.1),
    Math.fround(0.2),
    Math.fround(0.3),
    Math.fround(1.5),
    Math.fround(1.25),
    Math.fround(3.1415927),
    Math.fround(16777215),
    Math.fround(1e-38),
    Math.fround(1.1754942106924411e-38),
    Math.fround(1.401298464324817e-45),
    Math.fround(3.4028234663852886e38),
    Math.fround(-123456.75),
  ]
  const modeParams = [
    [0, 0],
    [0, 2],
    [0, 6],
    [0, 20],
    [1, 0],
    [1, 1],
    [2, 0],
    [2, 5],
    [3, 0],
    [3, 12],
    [4, 0],
    [5, 0],
  ]

  for (const polluteProto of [false, true]) {
    const { rt } = createRuntime({ polluteProto })
    for (const [mode, param] of modeParams) {
      for (const forceSign of [0, 1]) {
        for (const val of f64Vals) {
          const legacy = runFloatParts(rt.mires_fmt_float_parts, [val, 0, mode, param, forceSign], 7, 3)
          const split = runFloatParts(rt.mires_fmt_f64_parts, [val, mode, param, forceSign], 7, 3)
          assert.deepEqual(
            split,
            legacy,
            `f64 mismatch val=${val} mode=${mode} param=${param} forceSign=${forceSign}`,
          )
        }
        for (const val of f32Vals) {
          const legacy = runFloatParts(rt.mires_fmt_float_parts, [val, 1, mode, param, forceSign], 5, 2)
          const split = runFloatParts(rt.mires_fmt_f32_parts, [val, mode, param, forceSign], 5, 2)
          assert.deepEqual(
            split,
            legacy,
            `f32 mismatch val=${val} mode=${mode} param=${param} forceSign=${forceSign}`,
          )
        }
      }
    }

    // Sanity check that f32 and f64 shortest representations actually differ on 0.1f32 vs f64!
    const f32OneTenth = Math.fround(0.1)
    const asF32 = runFloatParts(rt.mires_fmt_f32_parts, [f32OneTenth, 1, 0, 0])
    const asF64 = runFloatParts(rt.mires_fmt_f64_parts, [f32OneTenth, 1, 0, 0])
    assert.equal(asF32.rendered, '0.1')
    assert.equal(asF64.rendered, '0.10000000149011612')
  }
})

test('_bsub_put O(1) provenance matching avoids O(N) memcmp on equal-length re-slices and sliding windows', () => {
  for (const polluteProto of [false, true]) {
    const { rt, unwind } = createRuntime({ polluteProto })
    const spy = spyMapGet(rt)

    // 1. All-'a' 128 KiB doc is worst-case for string `===` because every equal-length slice
    //    matches byte-for-byte across the entire 64 KiB window.
    const repeatDoc = 'a'.repeat(131072)
    const repeatRec = rt.bstr_bytes(repeatDoc)
    spy.reset()

    // Exact re-slice of the same range refreshes slot key pointer and preserves cached record identity.
    const rSub1 = rt.bstr_slice(repeatDoc, 100, 65636)
    const rRec1 = rt.bstr_bytes(rSub1)
    assert.equal(rRec1.$b, repeatRec.$b)
    assert.equal(rRec1.$o, 100)
    assert.equal(rRec1.$l, 65536)

    const rSub2 = rt.bstr_slice(repeatDoc, 100, 65636)
    const rRec2 = rt.bstr_bytes(rSub2)
    assert.equal(rRec2, rRec1, 'exact provenance re-slice must reuse cached view record')
    assert.equal(spy.total, 0)

    // 4,000 equal-length 64 KiB slices over an all-'a' 128 KiB doc: with O(N) `===` in _bsub_put,
    // 4,000 * 64 KiB * 4 slots = ~1 GiB of memcmp; with O(1) ($b, $o, $l) provenance matching this
    // completes in a few milliseconds.
    const t0 = Date.now()
    for (let i = 0; i < 4000; i++) {
      const off = (i % 64) * 16
      const win = rt.bstr_slice(repeatDoc, off, off + 65536)
      assert.equal(win.length, 65536)
    }
    const elapsed = Date.now() - t0
    assert.equal(spy.total, 0, 'equal-length sliding windows must incur 0 memo.map.get calls')
    assert.ok(elapsed < 2000, `expected O(1) _bsub_put, got ${elapsed}ms`)

    // 2. Pseudo-random 128 KiB doc verifies exact ($b, $o, $l) provenance across exact re-slices,
    //    nested child slices, and equal-length sliding windows with zero memo.map.get calls.
    const doc =
      makeDoc(32768, 1337) + makeDoc(32768, 1338) + makeDoc(32768, 1339) + makeDoc(32768, 1340)
    const docRec = rt.bstr_bytes(doc)
    spy.reset()

    const sub1 = rt.bstr_slice(doc, 100, 65636)
    const rec1 = rt.bstr_bytes(sub1)
    assert.equal(rec1.$b, docRec.$b)
    assert.equal(rec1.$o, 100)
    assert.equal(rec1.$l, 65536)

    const sub2 = rt.bstr_slice(doc, 100, 65636)
    const rec2 = rt.bstr_bytes(sub2)
    assert.equal(rec2, rec1, 'exact provenance re-slice must reuse cached view record')

    const nested = rt.bstr_slice(sub2, 50, 250)
    const nestedRec = rt.bstr_bytes(nested)
    assert.equal(nestedRec.$b, docRec.$b)
    assert.equal(nestedRec.$o, 150)
    assert.equal(nestedRec.$l, 200)

    for (let i = 0; i < 200; i++) {
      const off = i * 16
      const win = rt.bstr_slice(doc, off, off + 65536)
      const winRec = rt.bstr_bytes(win)
      assert.equal(winRec.$b, docRec.$b)
      assert.equal(winRec.$o, off)
      assert.equal(winRec.$l, 65536)
    }
    assert.equal(spy.total, 0)

    // 3. _bsub_set O(1) length-based miss-cache invalidation clears stale equal-length misses
    //    without clearing unrelated-length misses.
    const unmemo = makeDoc(50000, 4242)
    const sameLenMemo = makeDoc(50000, 4343)
    const diffLenMemo = makeDoc(12000, 4444)
    spy.reset()
    rt.bstr_slice(unmemo, 0, 128) // populates _bsub_miss0 with len=50000
    assert.equal(spy.countFor(unmemo), 1)
    rt.bstr_bytes(diffLenMemo) // len=12000 !== 50000 -> keeps _bsub_miss0
    rt.bstr_slice(unmemo, 10, 138)
    assert.equal(spy.countFor(unmemo), 1, 'different-length insert must keep _bsub_miss0')
    rt.bstr_bytes(sameLenMemo) // len=50000 === 50000 -> clears _bsub_miss0 in O(1)
    const unmemoRec = rt.bstr_bytes(unmemo)
    const unmemoSub = rt.bstr_slice(unmemo, 20, 220)
    const unmemoSubRec = rt.bstr_bytes(unmemoSub)
    assert.equal(unmemoSubRec.$b, unmemoRec.$b)
    assert.equal(unmemoSubRec.$o, 20)
    assert.equal(unmemoSubRec.$l, 200)

    unwind()
    assert.equal(rt._bsub_prop, null)
  }
})
