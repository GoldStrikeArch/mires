import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import test from 'node:test'
import vm from 'node:vm'

const texts = ['', '\ufeff', '\ufeff[]', '\ufeff\ufeffx', 'a\ufeffb', 'α😀\0', 'a'.repeat(4097), '\ufeff' + 'a'.repeat(4097)]
function runtime(source) {
  const context = vm.createContext({ TextEncoder, TextDecoder, Uint8Array })
  vm.runInContext(source, context)
  return context.__rt
}
function verify(rt) {
  // Rust UTF-8 decoding preserves every valid scalar, including a leading U+FEFF.
  for (const text of texts) {
    const bytes = new TextEncoder().encode(text), padded = new Uint8Array(bytes.length + 4)
    padded.set([0xff, 0xff]); padded.set(bytes, 2); padded.set([0xff, 0xff], bytes.length + 2)
    for (const input of [padded, Array.from(padded)]) {
      assert.equal(rt.fstr_out({ $b: input, $o: 2, $l: bytes.length }), text)
      assert.equal(rt.fstr_out({ $b: input, $o: 2, $l: bytes.length }), text, 'warm decoder must preserve the same text')
      assert.equal(rt.bstr_out(rt.bstr_of(input, 2, bytes.length)), text)
    }
    const bs = rt.bstr_in(text)
    assert.equal(rt.bstr_out(bs), text, 'Rust byte-string round trip')
    const encoded = rt.bstr_utf8_bytes(text)
    assert.equal(rt.fstr_out(encoded), text, 'Rust fat-slice UTF-8 round trip')
  }
  assert.equal(rt.fstr_out({ $b: undefined, $o: 0, $l: 0 }), '')
  assert.equal(rt.bstr_of(undefined, 0, 0), '')
}

const source = await readFile(new URL('../runtime/shim.js', import.meta.url), 'utf8')
test('runtime preserves UTF-8 scalars, BOMs and subrange boundaries', () => verify(runtime(source)))
test('runtime detects the original BOM-stripping decoder', () => {
  const faulty = source.replace('new TextDecoder("utf-8", { ignoreBOM: true })', 'new TextDecoder()')
  assert.notEqual(faulty, source)
  assert.throws(() => verify(runtime(faulty)), assert.AssertionError)
})

// ---------------------------------------------------------------------------------------------
// Byte strings, fat-slice UTF-8 views, and the memo that bounds re-encoding. Every expected
// byte sequence comes from the host's own TextEncoder.

const encoder = new TextEncoder()
const decoder = new TextDecoder('utf-8', { ignoreBOM: true })
const utf8 = (text) => Array.from(encoder.encode(text))
const view = (record) => Array.from(record.$b).slice(record.$o, record.$o + record.$l)
const label = (text) => JSON.stringify(text.slice(0, 12))
// A runtime whose microtasks are collected rather than run, so a test decides when the stack
// "unwinds".
function scheduled() {
  const jobs = []
  const context = vm.createContext({ TextEncoder, TextDecoder, Uint8Array, queueMicrotask: (job) => jobs.push(job) })
  vm.runInContext(source, context)
  return { rt: context.__rt, jobs, unwind: () => { while (jobs.length) jobs.shift()() } }
}

const astral = '😀'
const encodings = [
  '', 'a', 'ascii only, sixteen', 'exactly 16 chars', 'seventeen chars!!', '\0\x7f',
  '\x80', '߿', 'é', 'Grüße', 'ࠀ', '', '世界', astral, 'a' + astral + 'b',
  '\ufeff', '\ufeffBOM', 'x\ufeff',
  // Lone and misordered surrogates: the encoder writes U+FFFD (three bytes) for each.
  '\ud800', '\udc00', 'a\ud800', '\ud800b', '\udc00\ud800', '\ud800𐀀', astral + '\ud83d',
  'é'.repeat(4096), '世'.repeat(5000), astral.repeat(3000) + '\ud800',
  'a'.repeat(4096), 'a'.repeat(4097), 'a'.repeat(1 << 20), ('Grüße 世界 ' + astral).repeat(80000),
]

test('bstr_in, bstr_bytes, bstr_utf8_bytes and fstr_out agree with TextEncoder on every width, BOMs, lone surrogates and 1 MB', () => {
  const { rt } = scheduled()
  for (const text of encodings) {
    const want = utf8(text)
    const bs = rt.bstr_in(text)
    assert.equal(bs.length, want.length, `bstr len of ${label(text)}`)
    const record = rt.bstr_bytes(bs)
    assert.equal(record.$o, 0)
    assert.equal(record.$l, want.length, `len of ${label(text)}`)
    assert.ok(record.$b instanceof Uint8Array, 'byte-string view is a Uint8Array')
    assert.deepEqual(view(record), want, `bytes of ${label(text)}`)
    const expectedText = decoder.decode(encoder.encode(text))
    assert.equal(rt.bstr_out(bs), expectedText)
    assert.equal(rt.fstr_out(record), expectedText)
    const fused = rt.bstr_utf8_bytes(text)
    assert.deepEqual(view(fused), want, `bstr_utf8_bytes of ${label(text)}`)
    assert.equal(rt.fstr_out(fused), expectedText)
  }
})

test('bstr_in and bstr_utf8_bytes match TextEncoder on random UTF-16, including unpaired surrogates', () => {
  const { rt } = scheduled()
  let seed = 12345
  const next = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0)
  const units = [0x41, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xd800, 0xdbff, 0xdc00, 0xdfff, 0xe000, 0xfeff, 0xffff]
  for (let i = 0; i < 4000; i++) {
    const n = next() % 90
    let text = ''
    for (let j = 0; j < n; j++) text += String.fromCharCode(next() % 3 ? units[next() % units.length] : next() & 0xffff)
    const want = utf8(text)
    assert.equal(rt.bstr_in(text).length, want.length, JSON.stringify(text))
    assert.deepEqual(view(rt.bstr_utf8_bytes(text)), want, JSON.stringify(text))
  }
})

test('an encoder without encodeInto still produces the same bytes', () => {
  class OldEncoder { encode(text) { return encoder.encode(text) } }
  const context = vm.createContext({ TextEncoder: OldEncoder, TextDecoder, Uint8Array })
  vm.runInContext(source, context)
  for (const text of ['Grüße', '世界' + astral, '\ud800x', 'é'.repeat(5000), 'ascii']) {
    assert.deepEqual(view(context.__rt.bstr_utf8_bytes(text)), utf8(text), label(text))
    assert.deepEqual(view(context.__rt.bstr_bytes(context.__rt.bstr_in(text))), utf8(text), label(text))
  }
})

test('fstr_out and bstr_of read i8 elements and typed arrays as bytes', () => {
  const { rt } = scheduled()
  // `é` is C3 A9; as i8 elements those are -61 and -87. A negative byte is not ASCII.
  assert.equal(rt.fstr_out({ $b: [0x61, -61, -87, 0x62], $o: 0, $l: 4 }), 'aéb')
  assert.equal(rt.fstr_out({ $b: [-16, -97, -104, -128], $o: 0, $l: 4 }), astral)
  assert.equal(rt.bstr_out(rt.bstr_of([0x61, -61, -87, 0x62], 0, 4)), 'aéb')
  assert.equal(rt.bstr_out(rt.bstr_of([-16, -97, -104, -128], 0, 4)), astral)
  const typed = encoder.encode('xx' + 'Grüße' + 'yy')
  assert.equal(rt.fstr_out({ $b: typed, $o: 2, $l: typed.length - 4 }), 'Grüße')
  assert.equal(rt.fstr_out({ $b: encoder.encode('plain ascii'), $o: 0, $l: 11 }), 'plain ascii')
  const long = 'é'.repeat(3000)
  assert.equal(rt.fstr_out({ $b: utf8(long), $o: 0, $l: utf8(long).length }), long)
})

test('within one operation a byte string has one byte view, and _bstr_memo empties when the stack unwinds', () => {
  const { rt, jobs, unwind } = scheduled()
  const doc = 'line one\nline two\n'.repeat(500)
  const first = rt.bstr_bytes(doc)
  assert.equal(jobs.length, 1, 'the first insertion queues exactly one clearing microtask')
  for (let i = 0; i < 1000; i++) rt.bstr_bytes(`token ${i}`)
  assert.equal(rt.bstr_bytes(doc), first, 'same record within the operation')
  assert.equal(rt.bstr_bytes(doc.split('').join('')), first, 'equal content is the same key')
  assert.equal(jobs.length, 1, 'no further microtasks while armed')
  unwind()
  assert.equal(rt._bstr_memo.map.size, 0)
  assert.equal(rt._bstr_memo.bytes, 0)
  const second = rt.bstr_bytes(doc)
  assert.notEqual(second, first, 'a new operation encodes again')
  assert.deepEqual(view(second), view(first))
  assert.equal(jobs.length, 1, 'the next operation re-arms the clear')
})

test('_bstr_memo is bounded by bytes beyond its capacity, and a huge string survives its slices', () => {
  const { rt } = scheduled()
  const memo = rt._bstr_memo
  const budget = memo.budget
  assert.equal(budget, 4 * 1024 * 1024)
  const chunk = 'm'.repeat(64 * 1024 - 8)
  for (let i = 0; i < 200; i++) {
    const text = chunk + String(i).padStart(8, '0')
    const record = rt.bstr_bytes(text)
    assert.equal(record.$l, text.length)
    assert.equal(record.$b[record.$l - 1], text.charCodeAt(text.length - 1))
    assert.ok(memo.bytes <= budget, `held ${memo.bytes} bytes`)
    let total = 0
    for (const [key, value] of memo.map) {
      if (!memo.huge.some((h) => h.map === memo.map && h.key === key)) total += value.$l
    }
    assert.equal(total, memo.bytes, 'the byte count is exact')
  }
  const doc = ('# heading\n\n' + 'text '.repeat(40) + '\n').repeat(6000)
  assert.ok(doc.length > budget / 4)
  const record = rt.bstr_bytes(doc)
  for (let i = 0; i < 400; i++) {
    rt.bstr_bytes(chunk + 'x' + i)
    assert.equal(rt.bstr_bytes(doc), record, `document evicted after ${i} slices`)
  }
  const second = doc + 'b', third = doc + 'c'
  const r2 = rt.bstr_bytes(second)
  rt.bstr_bytes(third)
  assert.equal(memo.huge.length, 2)
  assert.equal(rt.bstr_bytes(second), r2)
  assert.notEqual(rt.bstr_bytes(doc), record, 'the oldest huge string was evicted')
})

test('without queueMicrotask the byte bound alone applies', () => {
  const rt = runtime(source)
  for (let i = 0; i < 100; i++) rt.bstr_bytes('n'.repeat(100 * 1024) + i)
  assert.ok(rt._bstr_memo.bytes <= rt._bstr_memo.budget)
  assert.equal(rt._bstr_memo.armed, true)
})

test('a mutable byte view (bstr_bytes_mut) is fresh, so a write through it never reaches the memo', () => {
  const { rt } = scheduled()
  const text = 'Hello World'
  const shared = rt.bstr_bytes(text)
  const mutable = rt.bstr_bytes_mut(text)
  assert.notEqual(mutable, shared)
  assert.notEqual(mutable.$b, shared.$b)
  assert.deepEqual(view(mutable), utf8(text))
  for (let i = 0; i < mutable.$l; i++) mutable.$b[i] |= 0x20
  assert.deepEqual(view(rt.bstr_bytes(text)), utf8(text), 'the shared view is untouched')
  assert.notEqual(rt.bstr_bytes_mut(text), mutable, 'never memoized')
})

function runtimeNoCodec() {
  const jobs = []
  const context = vm.createContext({ Uint8Array, queueMicrotask: (job) => jobs.push(job) })
  vm.runInContext(source, context)
  return { rt: context.__rt, jobs, unwind: () => { while (jobs.length) jobs.shift()() } }
}

test('pure-JS UTF-8 fallback without TextEncoder/TextDecoder matches native codecs on all inputs', () => {
  const { rt } = runtimeNoCodec()
  assert.equal(rt._encoder.value, null)
  assert.equal(rt._decoder.value, null)
  for (const text of [...texts, ...encodings]) {
    const want = utf8(text)
    const rec = rt.bstr_utf8_bytes(text)
    assert.equal(rec.$o, 0)
    assert.equal(rec.$l, want.length, `no-codec len of ${label(text)}`)
    assert.deepEqual(view(rec), want, `no-codec bytes of ${label(text)}`)
    const expectedText = decoder.decode(encoder.encode(text))
    assert.equal(rt.fstr_out(rec), expectedText)
    assert.equal(rt.bstr_out(rt.bstr_in(text)), expectedText)
    const encoded = rt._encoder.encode(text)
    assert.ok(encoded instanceof Uint8Array)
    assert.deepEqual(Array.from(encoded), want)
  }
  // Subrange boundaries & i8 negative bytes without TextDecoder.
  for (const text of texts) {
    const bytes = encoder.encode(text), padded = new Uint8Array(bytes.length + 4)
    padded.set([0xff, 0xff]); padded.set(bytes, 2); padded.set([0xff, 0xff], bytes.length + 2)
    for (const input of [padded, Array.from(padded)]) {
      assert.equal(rt.fstr_out({ $b: input, $o: 2, $l: bytes.length }), text)
    }
  }
  assert.equal(rt.fstr_out({ $b: [0x61, -61, -87, 0x62], $o: 0, $l: 4 }), 'aéb')
  assert.equal(rt.fstr_out({ $b: [-16, -97, -104, -128], $o: 0, $l: 4 }), astral)
})

test('pure-JS UTF-8 decoder matches TextDecoder(ignoreBOM: true) on invalid and random byte sequences', () => {
  const { rt } = runtimeNoCodec()
  const edgeBytes = [
    [], [0xef, 0xbb, 0xbf], [0xef, 0xbb, 0xbf, 0x41],
    [0xc0, 0x80], [0xc1, 0xbf], [0xc2, 0x7f], [0xc2, 0x80], [0xdf, 0xbf],
    [0xe0, 0x80, 0x80], [0xe0, 0x9f, 0xbf], [0xe0, 0xa0, 0x80], [0xe0, 0xa0],
    [0xe1, 0x80, 0x41], [0xe1, 0x80], [0xed, 0x9f, 0xbf], [0xed, 0xa0, 0x80], [0xed, 0xbf, 0xbf],
    [0xee, 0x80, 0x80], [0xef, 0xbf, 0xbf],
    [0xf0, 0x80, 0x80, 0x80], [0xf0, 0x8f, 0xbf, 0xbf], [0xf0, 0x90, 0x80, 0x80],
    [0xf0, 0x90, 0x80, 0x41], [0xf0, 0x90, 0x80], [0xf0, 0x90], [0xf0],
    [0xf4, 0x8f, 0xbf, 0xbf], [0xf4, 0x90, 0x80, 0x80], [0xf5, 0x80, 0x80, 0x80],
    [0x80], [0xbf], [0xff], [0xfe],
  ]
  for (const b of edgeBytes) {
    const u8 = new Uint8Array(b)
    assert.equal(rt.fstr_out({ $b: u8, $o: 0, $l: u8.length }), decoder.decode(u8), JSON.stringify(b))
  }
  let seed = 987654321
  const next = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0)
  const interesting = [0x00, 0x41, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xc1, 0xc2, 0xdf, 0xe0, 0xed, 0xee, 0xef, 0xf0, 0xf4, 0xf5, 0xff]
  for (let i = 0; i < 4000; i++) {
    const len = next() % 32
    const u8 = new Uint8Array(len)
    for (let j = 0; j < len; j++) u8[j] = (next() & 1) ? interesting[next() % interesting.length] : next() & 0xff
    assert.equal(rt.fstr_out({ $b: u8, $o: 0, $l: u8.length }), decoder.decode(u8))
  }
  const units = [0x41, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xd800, 0xdbff, 0xdc00, 0xdfff, 0xe000, 0xfeff, 0xffff]
  for (let i = 0; i < 2000; i++) {
    const n = next() % 90
    let text = ''
    for (let j = 0; j < n; j++) text += String.fromCharCode(next() % 3 ? units[next() % units.length] : next() & 0xffff)
    assert.deepEqual(view(rt.bstr_utf8_bytes(text)), utf8(text))
  }
})

test('source tracking and subslice cache make bstr_of -> bstr_bytes zero-copy', () => {
  const { rt, jobs, unwind } = scheduled()
  const doc = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!!'.repeat(2)
  const rec = rt.bstr_bytes(doc)
  assert.deepEqual(Object.getOwnPropertySymbols(rec.$b), [])
  assert.equal(rt.bstr_of(rec.$b, 0, doc.length), doc)

  // Subslices share the parent buffer with non-zero offsets without touching _bstr_memo.
  const s1 = rt.bstr_of(rec.$b, 4, 70)
  const s2 = rt.bstr_of(rec.$b, 10, 72)
  const r1 = rt.bstr_bytes(s1)
  const r2 = rt.bstr_bytes(s2)
  assert.equal(r1.$b, rec.$b)
  assert.equal(r1.$o, 4)
  assert.equal(r1.$l, 70)
  assert.equal(r2.$b, rec.$b)
  assert.equal(r2.$o, 10)
  assert.equal(rt._bstr_memo.map.has(s1), false)

  // Nested subslice preserves parent buffer provenance and offset arithmetic.
  const nested = rt.bstr_of(r1.$b, r1.$o + 2, 65)
  const rn = rt.bstr_bytes(nested)
  assert.equal(rn.$b, rec.$b)
  assert.equal(rn.$o, 6)
  assert.equal(rn.$l, 65)

  // Unwinding clears the subslice ring; turn 2 bstr_of re-arms queueMicrotask.
  unwind()
  assert.equal(rt._bstr_memo.map.size, 0)
  const turn2 = rt.bstr_of(rec.$b, 3, 70)
  assert.equal(jobs.length, 1)
  assert.equal(rt.bstr_bytes(turn2).$b, rec.$b)
  assert.equal(rt.bstr_bytes(turn2).$o, 3)
  unwind()
  assert.equal(rt.bstr_bytes(turn2).$o, 0)

  // Mutable buffers never share provenance with memoized views.
  const mut = rt.bstr_bytes_mut(doc)
  mut.$b[0] = 0x58
  assert.equal(rt.bstr_of(mut.$b, 0, doc.length), 'X' + doc.slice(1))
})

test('detach_str_memo detaches memoized bstr_bytes/bstr_bytes_const/bstr_utf8_bytes views and preserves live heap/stack buffers', () => {
  const rt = runtime(source)
  // 1. Short memoized bstr_bytes view + subslice
  const rec = rt.bstr_bytes('immutable-target')
  const detached = rt.detach_str_memo(rec)
  assert.notEqual(detached.$b, rec.$b)
  detached.$b[0] = 0x58 // 'X'
  assert.equal(rt.bstr_bytes('immutable-target').$b[0], 0x69) // 'i'
  assert.equal(rt.bstr_of(rec.$b, rec.$o, rec.$l), 'immutable-target')

  const sub = { $b: rec.$b, $o: 2, $l: 5 }
  const subDet = rt.detach_str_memo(sub)
  assert.notEqual(subDet.$b, rec.$b)
  assert.equal(subDet.$o, 0)
  assert.equal(subDet.$l, 5)
  subDet.$b[0] = 0x59
  assert.equal(rec.$b[2], 0x6d) // 'm'

  // 2. Long (>64B) memoized bstr_bytes & bstr_utf8_bytes views
  const longBstr = 'a'.repeat(80)
  const brec = rt.bstr_bytes(longBstr)
  const bdet = rt.detach_str_memo(brec)
  assert.notEqual(bdet.$b, brec.$b)
  bdet.$b[0] = 0x5a // 'Z'
  assert.equal(rt.bstr_bytes(longBstr).$b[0], 0x61) // 'a'

  const urec = rt.bstr_utf8_bytes('b'.repeat(80))
  const udet = rt.detach_str_memo(urec)
  assert.notEqual(udet.$b, urec.$b)
  udet.$b[0] = 0x5a
  assert.equal(rt.bstr_utf8_bytes('b'.repeat(80)).$b[0], 0x62)

  // 3. Live heap block (`Box<str>`) and plain stack buffer pass through unchanged (`===`).
  const heap = rt.alloc(4, 1)
  const heapSlice = rt.slice_from_parts(heap, 4, 1)
  assert.equal(rt.detach_str_memo(heapSlice), heapSlice)
  rt.dealloc(heap, 4, 1)

  const stackSlice = { $b: [97, 98, 99], $o: 0, $l: 3 }
  assert.equal(rt.detach_str_memo(stackSlice), stackSlice)
})

test('HostUtf16 helpers match Rust UTF-8 semantics on surrogates, White_Space, Ord, and UTF-16 slices', () => {
  const rt = runtime(source)

  // hstr_in: lone surrogates become U+FFFD; valid astral pairs & non-strings pass cleanly.
  assert.equal(rt.hstr_in('hello'), 'hello')
  assert.equal(rt.hstr_in('a' + astral + 'b'), 'a' + astral + 'b')
  assert.equal(rt.hstr_in('a\uD800b\uDC00c'), 'a\uFFFDb\uFFFDc')
  assert.equal(rt.hstr_in('\uDC00\uD800'), '\uFFFD\uFFFD')
  assert.equal(rt.hstr_in(undefined), undefined)

  // hstr_trim*: exact 25 Unicode White_Space chars (trims U+0085 NEL, keeps U+FEFF BOM).
  assert.equal(rt.hstr_trim('\u0085\u2003hello\u3000\u00A0'), 'hello')
  assert.equal(rt.hstr_trim('\uFEFFhello\uFEFF'), '\uFEFFhello\uFEFF')
  assert.equal(rt.hstr_trim_start('\u0085\t a '), 'a ')
  assert.equal(rt.hstr_trim_end(' a \u2028\u2029'), ' a')

  // hstr_cmp: exact Rust UTF-8 Ord even across BMP private-use (U+E000) vs astral (U+10000)!
  // In UTF-16, 0xD800 < 0xE000, so raw JS '<' gets U+10000 vs U+E000 WRONG.
  // In UTF-8 / Unicode scalar order, U+E000 < U+10000.
  assert.equal(rt.hstr_cmp('\uE000', '\u{10000}'), -1)
  assert.equal(rt.hstr_cmp('\u{10000}', '\uE000'), 1)
  assert.equal(rt.hstr_cmp('\uD7FF', '\u{10000}'), -1)
  assert.equal(rt.hstr_cmp('\uFFFF', '\u{10000}'), -1)
  assert.equal(rt.hstr_cmp('abc', 'abc'), 0)
  assert.equal(rt.hstr_cmp('ab', 'abc'), -1)
  assert.equal(rt.hstr_cmp('café', 'cafe'), 1)

  // hstr_from_utf16 / bstr_from_utf16: valid ASCII, BMP, astral, and lone-surrogate rejection.
  const u16Valid = new Uint16Array([0x63, 0x61, 0x66, 0x00e9, 0xd83d, 0xde00])
  assert.equal(rt.hstr_from_utf16(u16Valid, 0, u16Valid.length), 'café' + astral)
  assert.equal(rt.bstr_out(rt.bstr_from_utf16(u16Valid, 0, u16Valid.length)), 'café' + astral)
  const u16Ascii = new Uint16Array([0x68, 0x65, 0x6c, 0x6c, 0x6f])
  assert.equal(rt.bstr_from_utf16(u16Ascii, 0, u16Ascii.length), 'hello')
  const u16Bad = new Uint16Array([0x61, 0xd800, 0x62])
  assert.equal(rt.hstr_from_utf16(u16Bad, 0, u16Bad.length), null)
  assert.equal(rt.bstr_from_utf16(u16Bad, 0, u16Bad.length), null)

  // hstr_to_u16_vec / bstr_to_u16_vec / extend: exact Uint16Array round-trip including astral.
  const hv = rt.hstr_to_u16_vec('café' + astral, 0, 6, 0)
  assert.equal(hv.buf.constructor.name, 'Uint16Array')
  assert.deepEqual(Array.from(hv.buf.subarray(0, hv.len)), Array.from(u16Valid))
  const bs = rt.bstr_in('café' + astral)
  const bv = rt.bstr_to_u16_vec(bs, 0, bs.length, 0)
  assert.deepEqual(Array.from(bv.buf.subarray(0, bv.len)), Array.from(u16Valid))
  rt.hstr_extend_u16_vec(hv, '!', 0, 1, 0)
  assert.equal(hv.len, 7)
  assert.equal(hv.buf[6], 0x21)

  // bstr_out 1-entry cache hit returns identical result on repeated non-ASCII string.
  const repeated = rt.bstr_in('café/bar/baz')
  assert.equal(rt.bstr_out(repeated), 'café/bar/baz')
  assert.equal(rt.bstr_out(repeated), 'café/bar/baz')

  // hstr_from_utf16_lossy / bstr_from_utf16_lossy: replaces lone surrogates with U+FFFD.
  assert.equal(rt.hstr_from_utf16_lossy(u16Valid, 0, u16Valid.length), 'café' + astral)
  assert.equal(rt.hstr_from_utf16_lossy(u16Bad, 0, u16Bad.length), 'a\uFFFDb')
  assert.equal(rt.bstr_out(rt.bstr_from_utf16_lossy(u16Bad, 0, u16Bad.length)), 'a\uFFFDb')
  const u16Trail = new Uint16Array([0xdc00, 0xd83d, 0xde00, 0xd800])
  assert.equal(rt.hstr_from_utf16_lossy(u16Trail, 0, u16Trail.length), '\uFFFD' + astral + '\uFFFD')

  // str_eq_ignore_ascii_case: ASCII fold only (non-ASCII case stays distinct).
  assert.equal(rt.str_eq_ignore_ascii_case('Hello_123', 'hELLO_123'), true)
  assert.equal(rt.str_eq_ignore_ascii_case('cafÉ', 'café'), false)
  assert.equal(rt.str_eq_ignore_ascii_case('abc', 'abcd'), false)

  // str_trim_ascii*: trims only [\t, \n, \x0C, \r, ' '] (NOT \x0B or \u00A0).
  assert.equal(rt.str_trim_ascii(' \t\n\f\rabc\r\f\n\t '), 'abc')
  assert.equal(rt.str_trim_ascii('\x0Babc\u00A0'), '\x0Babc\u00A0')
  assert.equal(rt.str_trim_ascii_start(' \tabc '), 'abc ')
  assert.equal(rt.str_trim_ascii_end(' abc\r\n'), ' abc')

  // hstr_replace: exact Rust semantics including $&, $$, empty pattern on astral scalars, and limit.
  assert.equal(rt.hstr_replace('a-b-c', '-', '$&$1$$', -1), 'a$&$1$$b$&$1$$c')
  assert.equal(rt.hstr_replace('a-b-c', '-', 'X', 1), 'aXb-c')
  assert.equal(rt.hstr_replace('a-b-c', '-', 'X', 0), 'a-b-c')
  assert.equal(rt.hstr_replace('', '', 'X', -1), 'X')
  assert.equal(rt.hstr_replace('a' + astral + 'b', '', '-', -1), '-a-' + astral + '-b-')
  assert.equal(rt.hstr_replace('ab', '', '-', 2), '-a-b')

  // hstr_chars_{next, next_back, count}: astral surrogate pair aware.
  const c1 = { s: 'a' + astral + 'é', i: 0, e: ('a' + astral + 'é').length }
  assert.equal(rt.hstr_chars_next(c1), 0x61)
  assert.equal(rt.hstr_chars_next_back(c1), 0xe9)
  assert.equal(rt.hstr_chars_next(c1), 0x1f600)
  assert.equal(rt.hstr_chars_next(c1), -1)
  assert.equal(rt.hstr_chars_next_back(c1), -1)
  const c2 = { s: 'a' + astral + 'é', i: 0, e: ('a' + astral + 'é').length }
  assert.equal(rt.hstr_chars_count(c2), 3)

  // bstr_slice_{contains, starts_with, ends_with}.
  assert.equal(rt.bstr_slice_contains('abcdef', 1, 3, 0x63), true)
  assert.equal(rt.bstr_slice_contains('abcdef', 1, 3, 0x65), false)
  const needle = new Uint8Array([0x62, 0x63])
  assert.equal(rt.bstr_slice_starts_with('abcdef', 1, 4, needle, 0, 2), true)
  assert.equal(rt.bstr_slice_ends_with('abcdef', 1, 2, needle, 0, 2), true)
  assert.equal(rt.bstr_slice_ends_with('abcdef', 1, 4, needle, 0, 2), false)

  // bstr_pop_non_ascii: 1..4 byte UTF-8 trailing scalar decoding.
  for (const ch of ['A', 'é', '€', '🦀']) {
    const bs = rt.bstr_in('x' + ch)
    const packed = rt.bstr_pop_non_ascii(bs)
    assert.equal(packed >>> 3, ch.codePointAt(0))
    assert.equal(packed & 7, encoder.encode(ch).length)
  }

  // hstr_is_well_formed / hstr_to_well_formed / ustr_reverse.
  assert.equal(rt.hstr_is_well_formed('café' + astral), true)
  assert.equal(rt.hstr_is_well_formed('a\ud800b'), false)
  assert.equal(rt.hstr_is_well_formed('\udc00'), false)
  assert.equal(rt.hstr_to_well_formed('café' + astral), 'café' + astral)
  assert.equal(rt.hstr_to_well_formed('a\ud800b\udc00'), 'a\ufffdb\ufffd')
  assert.equal(rt.ustr_reverse('abcdef', 1, 5), 'aedcbf')
  assert.equal(rt.ustr_reverse('abc', 1, 2), 'abc')
})

test('utf8_byte_len and utf8_cmp_utf16 match exact Rust UTF-8 semantics with and without Buffer', () => {
  const rtNoBuf = runtime(source)
  const ctxWithBuf = vm.createContext({ TextEncoder, TextDecoder, Uint8Array, Buffer })
  vm.runInContext(source, ctxWithBuf)
  const rtWithBuf = ctxWithBuf.__rt

  const byteCmp = (a, b) => {
    const ba = encoder.encode(a)
    const bb = encoder.encode(b)
    const n = Math.min(ba.length, bb.length)
    for (let i = 0; i < n; i++) {
      if (ba[i] !== bb[i]) return ba[i] < bb[i] ? -1 : 1
    }
    return ba.length < bb.length ? -1 : ba.length > bb.length ? 1 : 0
  }

  const samples = [
    '',
    'a',
    'hello',
    'exactly 16 chars',
    'a'.repeat(64),
    'a'.repeat(65),
    'a'.repeat(200),
    'é',
    'café',
    '€',
    '\u007f',
    '\u0080',
    '\u07ff',
    '\u0800',
    '\ud7ff',
    '\ue000',
    '\ufeff',
    '\uffff',
    '\u{10000}',
    '\u{103ff}',
    '\u{10400}',
    '😀',
    '🦀',
    '\u{10ffff}',
    'a'.repeat(70) + 'é' + '€' + '😀',
    'é'.repeat(40) + '😀'.repeat(20),
    'prefix\ue000tail',
    'prefix\u{10000}tail',
    'prefix\uffff',
    'prefix😀',
    '\u{1f600}a',
    '\u{1f600}b',
    '\u{1f601}',
  ]

  for (const rt of [rtNoBuf, rtWithBuf]) {
    for (const s of samples) {
      assert.equal(rt.utf8_byte_len(s), encoder.encode(s).length, `utf8_byte_len(${JSON.stringify(s.slice(0, 20))})`)
    }
    // Lone surrogates match TextEncoder U+FFFD (3 bytes each).
    for (const bad of ['\ud800', '\udc00', 'a\ud800b', '\udc00\ud800', astral + '\ud800']) {
      assert.equal(rt.utf8_byte_len(bad), encoder.encode(bad).length, `utf8_byte_len lone surrogate`)
    }
    // Exhaustive pairwise UTF-8 byte-order verification across all boundary samples.
    for (const a of samples) {
      for (const b of samples) {
        const want = byteCmp(a, b)
        assert.equal(rt.utf8_cmp_utf16(a, b), want, `utf8_cmp_utf16(${JSON.stringify(a.slice(0, 16))}, ${JSON.stringify(b.slice(0, 16))})`)
        assert.equal(rt.hstr_cmp(a, b), want, `hstr_cmp(${JSON.stringify(a.slice(0, 16))}, ${JSON.stringify(b.slice(0, 16))})`)
      }
    }
    // Explicit critical boundary checks: U+D7FF < U+E000 < U+FFFF < U+10000 < U+1F600 < U+10FFFF.
    assert.equal(rt.utf8_cmp_utf16('\ud7ff', '\ue000'), -1)
    assert.equal(rt.utf8_cmp_utf16('\ue000', '\uffff'), -1)
    assert.equal(rt.utf8_cmp_utf16('\ue000', '\u{10000}'), -1)
    assert.equal(rt.utf8_cmp_utf16('\u{10000}', '\ue000'), 1)
    assert.equal(rt.utf8_cmp_utf16('\uffff', '\u{10000}'), -1)
    assert.equal(rt.utf8_cmp_utf16('\u{10000}', '😀'), -1)
    assert.equal(rt.utf8_cmp_utf16('😀', '\u{10ffff}'), -1)
    assert.equal(rt.utf8_cmp_utf16('😀', '😀'), 0)
  }
})
