#!/usr/bin/env node
// Self-test of the harness's own logic, on synthetic modules (no toolchain needed): canonical
// forms, the Williams design's balance, the checker's case semantics (async contract, both-threw,
// normalisation, bytes and json forms), the timing protocol's gate and async path, and, in Chrome
// and Firefox, that browser cells run the code under test in the page realm.
//
//   node tools/selftest.mjs [--receipts <dir>] [--node-only]
//                                                 (<dir> inside the repository: the browser test
//                                                 serves its scratch modules from there)

import { verifyToolchains } from './lib/toolchains.mjs'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { relative, resolve, sep } from 'node:path'
import { pathToFileURL } from 'node:url'

import { CanonicalError, canonicalText, digestText, inputText, stringifyPreservingNegZero } from './lib/canonical.mjs'
import { runCheck } from './lib/check-runner.mjs'
import { balancedOrders, runCell, williamsRows } from './lib/protocol.mjs'
import { attributeRequest, openBrowser, runWatched, startServer } from './lib/browser.mjs'
import { runNodeCell } from './lib/cells.mjs'
import { buildLockPath, componentsOf, componentSources, compositeFreshness, frozenLockPath, manifestPath } from './lib/composite.mjs'
import { currentBinding, directoryDigest, fileRecord, guardProblem, harnessIdentity, harnessRoot, loadRegistry, moduleGraph, readJson, receiptPaths, repositoryRoot, sourceInventory, writeJson } from './lib/registry.mjs'
import { codeLines, embeddedJs, moduleState, SYNTAX } from './lib/source-stats.mjs'

let passed = 0
let skipped = 0
const nodeOnly = process.argv.includes('--node-only')
async function test(name, body) {
  await body()
  passed++
  process.stdout.write(`ok ${name}\n`)
}
async function browserTest(name, body) {
  if (nodeOnly) {
    skipped++
    process.stdout.write(`skip ${name} (--node-only)\n`)
    return
  }
  await test(name, body)
}

// Scratch modules go to <receipts>/selftest (default build/library-matrix/selftest) and are removed.
const receiptsIndex = process.argv.indexOf('--receipts')
const dir = resolve(receiptsIndex !== -1 && process.argv[receiptsIndex + 1] ? resolve(process.argv[receiptsIndex + 1]) : resolve(repositoryRoot, 'build/library-matrix'), 'selftest')
rmSync(dir, { recursive: true, force: true })
mkdirSync(dir, { recursive: true })
const module = (name, source) => {
  const path = resolve(dir, `${name}.mjs`)
  writeFileSync(path, source)
  return pathToFileURL(path).href
}

await test('one toolchain per language across fresh builds', () => {
  const built = (language, version) => ({ fresh: true, receipt: { language, meta: { toolchain: { version } } } })
  verifyToolchains([built('a', 1), built('b', 2), built('a', 1)])
  assert.throws(() => verifyToolchains([built('a', 1), built('a', 2)]), /Mixed/)
})

await test('timing requires a current Node guard, including for browser-only tasks', () => {
  const expected = { artifact: { sha256: 'binary' }, binding: { digest: 'binding' }, harness: { sha256: 'check' } }
  const cell = { ...expected, environmentIdentity: { version: process.version }, environment: 'node', status: 'guard-only', guard: {} }
  assert.equal(guardProblem(cell, expected), null)
  for (const invalid of [null, { ...cell, environment: 'chrome' }, { ...cell, status: 'fail' },
    { ...cell, guard: null }, { ...cell, artifact: {} }, { ...cell, guard: { violations: ['fetch'] } }]) {
    assert.equal(guardProblem(invalid, expected).status, 'runtime-guard')
  }
})

await test('string form is exact, lone surrogates included', () => {
  assert.notEqual(canonicalText('\ud800', 'string'), canonicalText('�', 'string'))
  assert.equal(canonicalText('a\nb', 'string'), '"a\\nb"')
  assert.throws(() => canonicalText(1, 'string'), CanonicalError)
})

await test('bytes form requires a Uint8Array', () => {
  assert.equal(canonicalText(new Uint8Array([0, 255, 16]), 'bytes'), 'bytes:00ff10')
  assert.throws(() => canonicalText([0, 255], 'bytes'), CanonicalError)
  assert.throws(() => canonicalText(new Uint16Array([1]), 'bytes'), CanonicalError)
})

await test('json form keeps key order, sparse holes, -0, NaN and undefined apart, refuses non-plain objects', () => {
  assert.notEqual(canonicalText({ a: 1, b: 2 }, 'json'), canonicalText({ b: 2, a: 1 }, 'json'))
  assert.notEqual(canonicalText(Array(1), 'json'), canonicalText([undefined], 'json'))
  assert.equal(canonicalText(Array(1), 'json'), '[<hole>]')
  assert.notEqual(canonicalText(-0, 'json'), canonicalText(0, 'json'))
  assert.equal(canonicalText([NaN, undefined, null, 1n, Infinity], 'json'), '[NaN,undefined,null,1n,Infinity]')
  assert.throws(() => canonicalText(new Map(), 'json'), CanonicalError)
  assert.throws(() => canonicalText({ when: new Date(0) }, 'json'), CanonicalError)
  const cycle = {}
  cycle.self = cycle
  assert.throws(() => canonicalText(cycle, 'json'), CanonicalError)
})

await test('Williams design: positions and adjacent pairs balanced for 2..6 arms', () => {
  for (let n = 2; n <= 6; n++) {
    const rows = williamsRows(n)
    for (let position = 0; position < n; position++) {
      const counts = new Array(n).fill(0)
      for (const row of rows) counts[row[position]]++
      assert.equal(new Set(counts).size, 1, `n=${n} position ${position}`)
    }
    const pairs = new Map()
    for (const row of rows) for (let index = 1; index < n; index++) pairs.set(`${row[index - 1]}>${row[index]}`, (pairs.get(`${row[index - 1]}>${row[index]}`) || 0) + 1)
    assert.equal(pairs.size, n * (n - 1), `n=${n} every ordered pair adjacent`)
    assert.equal(new Set(pairs.values()).size, 1, `n=${n} pairs equally often`)
  }
  let state = 1
  const random = () => ((state = (state * 48271) % 2147483647) / 2147483647)
  const orders = balancedOrders(3, 12, random)
  for (let arm = 0; arm < 3; arm++) assert.equal(orders.filter((order) => order[0] === arm).length, 4)
})

const reference = module('reference', 'export function run(input) { if (input.fail) throw new Error("bad input"); return input.text.toUpperCase() }')
const cases = [{ id: 'a', input: { text: 'abc' } }, { id: 'b', input: { text: 'ü😀' } }, { id: 'c', input: { text: '', fail: true } }]

await test('checker: equal, different, both-threw, port-error', async () => {
  const good = module('good', 'export function run(input) { if (input.fail) throw new TypeError("other message"); return input.text.toUpperCase() }')
  const wrong = module('wrong', 'export function run(input) { if (input.fail) return ""; return input.text.toLowerCase() }')
  const throwing = module('throwing', 'export function run(input) { throw new Error("port bug") }')
  const output = { form: 'string', async: false }
  const ok = await runCheck({ referenceUrl: reference, portUrl: good, output, cases })
  assert.deepEqual(ok.cases.map((item) => item.status), ['equal', 'equal', 'equal'])
  assert.equal(ok.cases[2].note, 'both-threw')
  const bad = await runCheck({ referenceUrl: reference, portUrl: wrong, output, cases })
  assert.deepEqual(bad.cases.map((item) => item.status), ['different', 'different', 'different'])
  assert.equal(bad.cases[0].difference.index, 1)
  const error = await runCheck({ referenceUrl: reference, portUrl: throwing, output, cases: cases.slice(0, 1) })
  assert.equal(error.cases[0].status, 'error')
})

await test('checker: a Promise from a synchronous library fails; an async library is awaited; sync throw vs async rejection differs', async () => {
  const asyncPort = module('async-port', 'export async function run(input) { return input.text.toUpperCase() }')
  const asyncReference = module('async-reference', 'export async function run(input) { return input.text.toUpperCase() }')
  const sync = await runCheck({ referenceUrl: reference, portUrl: asyncPort, output: { form: 'string', async: false }, cases: cases.slice(0, 2) })
  assert.deepEqual(sync.cases.map((item) => item.status), ['different', 'different'])
  const awaited = await runCheck({ referenceUrl: asyncReference, portUrl: asyncPort, output: { form: 'string', async: true }, cases: cases.slice(0, 2) })
  assert.deepEqual(awaited.cases.map((item) => item.status), ['equal', 'equal'])
  const syncThrower = module('sync-thrower', 'export function run() { throw new TypeError("sync") }')
  const asyncRejecter = module('async-rejecter', 'export async function run() { throw new RangeError("async") }')
  const rejectVsThrow = await runCheck({ referenceUrl: asyncRejecter, portUrl: syncThrower, output: { form: 'json', async: true }, cases: cases.slice(0, 1) })
  assert.equal(rejectVsThrow.cases[0].status, 'different')
  assert.match(rejectVsThrow.cases[0].reason, /error channel differs/)
  const throwVsReject = await runCheck({ referenceUrl: syncThrower, portUrl: asyncRejecter, output: { form: 'json', async: true }, cases: cases.slice(0, 1) })
  assert.equal(throwVsReject.cases[0].status, 'different')
  assert.match(throwVsReject.cases[0].reason, /error channel differs/)
  const bothReject = await runCheck({ referenceUrl: asyncRejecter, portUrl: asyncRejecter, output: { form: 'json', async: true }, cases: cases.slice(0, 1) })
  assert.equal(bothReject.cases[0].status, 'equal')
  assert.equal(bothReject.cases[0].note, 'both-threw')
})

await test('checker: bytes and json forms, and a named normalisation', async () => {
  const bytesReference = module('bytes-reference', 'export function run(input) { return Uint8Array.from([input.n, 1, 2]) }')
  const bytesPort = module('bytes-port', 'export function run(input) { return Uint8Array.from([input.n, 9, 2]) }')
  const zeroSecond = module('normalise', 'export const name = "zero-byte-1"; export function apply(value) { const copy = Uint8Array.from(value); copy[1] = 0; return copy }')
  const bytes = [{ id: 'x', input: { n: 7 } }]
  const strict = await runCheck({ referenceUrl: bytesReference, portUrl: bytesPort, output: { form: 'bytes', async: false }, cases: bytes })
  assert.equal(strict.cases[0].status, 'different')
  const normalised = await runCheck({ referenceUrl: bytesReference, portUrl: bytesPort, normalisationUrl: zeroSecond, output: { form: 'bytes', async: false }, cases: bytes })
  assert.equal(normalised.cases[0].status, 'equal')
  const jsonReference = module('json-reference', 'export function run() { return { a: 1, b: [1, 2] } }')
  const jsonReordered = module('json-reordered', 'export function run() { return { b: [1, 2], a: 1 } }')
  const json = await runCheck({ referenceUrl: jsonReference, portUrl: jsonReordered, output: { form: 'json', async: false }, cases: bytes })
  assert.equal(json.cases[0].status, 'different')
})

await test('protocol: gate refuses a mismatch before timing; sync and async cells time', async () => {
  const wrong = module('wrong-cell', 'export function run(input) { return input.text }')
  const config = (arms, output, extra = {}) => ({
    library: 'self', port: 'p', case: 'a', design: 'triplet', arms, input: { text: 'abc' }, output,
    comparisons: [{ name: 'port/js', of: ['port-a', 'js'] }, { name: 'A/A', of: ['port-a', 'port-b'] }],
    warmups: 1, samples: 4, minSampleMs: 2, baseIterations: 1, seed: 7, aaRange: [0.001, 1000], ...extra,
  })
  const arms = (port) => [
    { key: 'port-a', label: 'A', kind: 'port', url: `${port}?instance=a` },
    { key: 'js', label: 'J', kind: 'reference', url: reference },
    { key: 'port-b', label: 'B', kind: 'port', url: `${port}?instance=b` },
  ]
  const refused = await runCell(config(arms(wrong), { form: 'string', async: false }))
  assert.equal(refused.status, 'checksum-mismatch')
  assert.ok(refused.arms.every((arm) => arm.sampleMs === undefined))
  const good = module('good-cell', 'export function run(input) { return input.text.toUpperCase() }')
  const timed = await runCell(config(arms(good), { form: 'string', async: false }))
  assert.equal(timed.status, 'ok', JSON.stringify(timed.error))
  assert.equal(timed.order.length, 4)
  assert.deepEqual(timed.comparisons.map((comparison) => comparison.name), ['port/js', 'A/A'])
  const expectedWrong = await runCell(config(arms(good), { form: 'string', async: false }, { expectedChecksum: 'sha256:00' }))
  assert.equal(expectedWrong.status, 'checksum-mismatch')
  const asyncGood = module('async-cell', 'export async function run(input) { return input.text.toUpperCase() }')
  const asyncReference = module('async-cell-reference', 'export async function run(input) { return input.text.toUpperCase() }')
  const asyncArms = [
    { key: 'port-a', label: 'A', kind: 'port', url: `${asyncGood}?instance=a` },
    { key: 'js', label: 'J', kind: 'reference', url: asyncReference },
    { key: 'port-b', label: 'B', kind: 'port', url: `${asyncGood}?instance=b` },
  ]
  const asyncCell = await runCell(config(asyncArms, { form: 'string', async: true }))
  assert.equal(asyncCell.status, 'ok', JSON.stringify(asyncCell.error))
})

await test('checker: identity memoisation and argument mutation fail the call sequence', async () => {
  const output = { form: 'string', async: false }
  const objects = [{ id: 'a', input: { text: 'abc' } }, { id: 'b', input: { text: 'xyz' } }]
  const memo = module('memo', 'let last; let cached; export function run(input) { if (input === last) return cached; last = input; cached = input.text.toUpperCase(); return cached }')
  const memoised = await runCheck({ referenceUrl: reference, portUrl: memo, output, cases: objects })
  assert.deepEqual(memoised.cases.map((item) => [item.status, item.failedStep]), [['different', 'rewritten'], ['different', 'rewritten']])
  const mutating = module('mutating', 'export function run(input) { const out = input.text.toUpperCase(); input.text = ""; return out }')
  const mutated = await runCheck({ referenceUrl: reference, portUrl: mutating, output, cases: objects })
  assert.ok(mutated.cases.every((item) => item.status === 'different' && item.failedStep === 'first'), JSON.stringify(mutated.cases))
  assert.match(mutated.cases[0].reason, /mutation/)
  const reorderRef = module('reorder-ref', 'export function run() { return 1 }')
  const reorderPort = module('reorder-port', 'export function run(v) { const a = v.a; delete v.a; v.a = a; return 1 }')
  const reordered = await runCheck({ referenceUrl: reorderRef, portUrl: reorderPort, output: { form: 'json', async: false }, cases: [{ id: 'k', input: { a: 1, b: 2 } }] })
  assert.equal(reordered.cases[0].status, 'different')
  assert.match(reordered.cases[0].reason, /mutation/)
})

await test('protocol: fresh input per call; hot-path divergence and argument mutation are handled', async () => {
  const config = (port, extra = {}) => ({
    library: 'self', port: 'p', case: 'a', design: 'triplet', input: { text: 'abc' }, output: { form: 'string', async: false },
    arms: [
      { key: 'port-a', label: 'A', kind: 'port', url: `${port}?instance=a` },
      { key: 'js', label: 'J', kind: 'reference', url: reference },
      { key: 'port-b', label: 'B', kind: 'port', url: `${port}?instance=b` },
    ],
    comparisons: [{ name: 'port/js', of: ['port-a', 'js'] }, { name: 'A/A', of: ['port-a', 'port-b'] }],
    warmups: 1, samples: 3, minSampleMs: 2, baseIterations: 10, seed: 11, aaRange: [0.001, 1000], ...extra,
  })
  const hot = module('hot', 'let calls = 0; export function run(input) { calls++; return calls > 20 ? "" : input.text.toUpperCase() }')
  const hotCell = await runCell(config(hot))
  assert.equal(hotCell.status, 'output-mismatch', JSON.stringify(hotCell.mismatch))
  assert.equal(hotCell.comparisons, undefined)
  const memo = module('memo-cell', 'globalThis.__matrixMemoHits = 0; let last; let cached; export function run(input) { if (input === last) { globalThis.__matrixMemoHits++; return cached } last = input; cached = input.text.toUpperCase(); return cached }')
  const memoCell = await runCell(config(memo))
  assert.equal(memoCell.status, 'ok')
  assert.equal(globalThis.__matrixMemoHits, 0, 'no timed call may see an input object twice')
  const mutating = module('mutating-cell', 'export function run(input) { const out = input.text.toUpperCase(); input.text += "!"; return out }')
  const mutatingCell = await runCell(config(mutating))
  assert.equal(mutatingCell.status, 'ok', 'a port mutating its own clone cannot change any other call')
  assert.ok(mutatingCell.arms.every((arm) => arm.verifiedOutputs > 0))
})

await test('checker: a port returning a value the output form rejects is not "both threw"', async () => {
  const throwing = module('always-throws', 'export function run() { throw new Error("no") }')
  const mapPort = module('returns-map', 'export function run() { return new Map() }')
  const thrower = module('port-throws', 'export function run() { throw new TypeError("other") }')
  const objects = [{ id: 'a', input: { text: 'x' } }]
  const loophole = await runCheck({ referenceUrl: throwing, portUrl: mapPort, output: { form: 'json', async: false }, cases: objects })
  assert.equal(loophole.cases[0].status, 'different')
  assert.match(loophole.cases[0].reason, /outside the output form/)
  const both = await runCheck({ referenceUrl: throwing, portUrl: thrower, output: { form: 'json', async: false }, cases: objects })
  assert.equal(both.cases[0].status, 'equal')
  const badReference = await runCheck({ referenceUrl: mapPort, portUrl: mapPort, output: { form: 'json', async: false }, cases: objects })
  assert.equal(badReference.cases[0].status, 'reference-error')
})

await test('checker: the network guard blocks fetch during the port phase only', async () => {
  const fetching = module('fetching', 'export function run(input) { try { fetch("http://127.0.0.1:9/x").catch(() => {}) } catch {} return input.text.toUpperCase() }')
  const result = await runCheck({ referenceUrl: reference, portUrl: fetching, output: { form: 'string', async: false }, cases: cases.slice(0, 1) })
  assert.ok(result.guard.violations.includes('fetch'))
  assert.equal(typeof globalThis.fetch, 'function')
  const allowed = await runCheck({ referenceUrl: reference, portUrl: fetching, guard: { network: 'allowed' }, output: { form: 'string', async: false }, cases: cases.slice(0, 1) })
  assert.deepEqual(allowed.guard.violations, [])
})

await test('protocol: oracle in a separate process, identical batches and disjoint challenges', async () => {
  const variantUrl = module('variant', 'export function variant(input, k) { return { text: input.text, k } }')
  const recorder = module('recorder', `
    const tag = new URL(import.meta.url).searchParams.get("instance")
    const seen = (globalThis.__matrixSeen ||= {})[tag] = []
    export function run(input) { seen.push(input.k); return input.text.toUpperCase() }
  `)
  const config = {
    library: 'self', port: 'p', case: 'a', design: 'triplet', input: { text: 'abc' }, output: { form: 'string', async: false },
    arms: [
      { key: 'port-a', label: 'A', kind: 'port', url: recorder + '?instance=a' },
      { key: 'js', label: 'J', kind: 'reference', url: recorder + '?instance=js' },
      { key: 'port-b', label: 'B', kind: 'port', url: recorder + '?instance=b' },
    ],
    comparisons: [{ name: 'port/js', of: ['port-a', 'js'] }, { name: 'A/A', of: ['port-a', 'port-b'] }],
    warmups: 1, samples: 6, minSampleMs: 2, baseIterations: 1, fixedIterations: 3, seed: 5,
    variantUrl, referenceUrl: recorder + '?instance=js', aaRange: [0.001, 1000],
    expectedChecksum: await digestText(canonicalText('ABC', 'string')),
  }
  const prepare = () => runNodeCell(resolve(harnessRoot, 'tools/bench-cell.mjs'),
    { ...config, prepare: true, challengeCount: config.arms.length }, { cwd: harnessRoot, callTimeoutMs: 30000 })
  const { plan } = await prepare()
  assert.notEqual(plan.pickSeed, (await prepare()).plan.pickSeed)
  assert.equal((await runCell(config)).status, 'error', 'a missing oracle plan must refuse timing')
  for (const calls of Object.values(globalThis.__matrixSeen)) calls.length = 0
  const cell = await runCell({ ...config, plan })
  assert.equal(cell.status, 'ok', JSON.stringify(cell.error ?? cell.mismatch))
  assert.equal(cell.samplesBalanced, true)
  for (const [index, tag] of ['a', 'js', 'b'].entries()) {
    assert.deepEqual(globalThis.__matrixSeen[tag], [undefined, ...Array.from({length: 21}, (_, i) => i + 1), 22 + index, undefined])
    assert.equal(cell.arms[index].verifiedOutputs, 1 + plan.selected.reduce((n, i) => n + (i === 2 ? 1 : 2), 0))
  }
  const wrong = module('wrong-variant', 'export function run(input) { return input.k ? "" : input.text.toUpperCase() }')
  const bad = await runCell({ ...config, plan, arms: config.arms.map(arm => arm.kind === 'port' ? { ...arm, url: wrong } : arm) })
  assert.equal(bad.status, 'output-mismatch')
  assert.equal(bad.comparisons, undefined)
  const refused = await runCell({ ...config, plan, aaRange: [1e10, 2e10] })
  assert.equal(refused.status, 'aa-out-of-range')
  assert.equal(refused.comparisons, undefined)
  const tampered = structuredClone(plan)
  tampered.expected[3].inputDigest = 'wrong'
  assert.equal((await runCell({ ...config, plan: tampered })).status, 'error')
})

await test('registry: literal dynamic imports are bound, computed ones are errors', async () => {
  module('lazy-target', 'export const x = 1')
  const lazy = resolve(dir, 'lazy.mjs')
  writeFileSync(lazy, 'export async function run() { return (await import("./lazy-target.mjs")).x }')
  const graph = await moduleGraph(lazy)
  assert.deepEqual(graph.modules.map((item) => item.path.split('/').pop()), ['lazy.mjs', 'lazy-target.mjs'])
  const computed = resolve(dir, 'computed.mjs')
  writeFileSync(computed, 'const name = "./lazy-target.mjs"; export async function run() { return import(name) }')
  assert.match((await moduleGraph(computed)).errors.join(' '), /computed specifier/)
})

await test('source stats: embedded JS, eval references and module state', () => {
  const kotlin = 'fun a() = js( "1 + 1")\nfun b() = js(\"\"\"\n  var x = 1;\n  x + 1\n\"\"\")\n// js("in a comment")\nval s = "js(\\"in a string\\")"\n'
  const found = embeddedJs(kotlin, 'kotlin')
  assert.deepEqual(found.constructs.map((item) => item.lines), [1, 4])
  const rescript = '%%raw(`\nfunction f() {}\n`)\nlet g = %raw(`1`)\n'
  assert.deepEqual(embeddedJs(rescript, 'rescript').constructs.map((item) => [item.marker, item.lines]), [['%%raw', 3], ['%raw', 1]])
  assert.equal(embeddedJs('[%%mel.raw {|function f() {}|}]\n', 'melange').constructs.length, 1)
  assert.equal(embeddedJs('%%raw(`\nconst m = globalThis["ev" + "al"]("import(x)")\nconst u = import.meta.url\n`)\n', 'rescript').evalReferences.length, 2)
  assert.equal(embeddedJs('let f = Js.Unsafe.global##.eval in ()\n', 'jsoo').evalReferences.length, 1)
  assert.equal(embeddedJs('val e = js.Dynamic.global.eval("1")\n', 'scalajs').evalReferences.length, 1)
  assert.equal(embeddedJs('js.Global.Get("eval").Invoke("1")\n', 'gopherjs').evalReferences.length, 1)
  assert.equal(embeddedJs('#[js(call = "eval")]\nfn e(code: JsValue) -> JsValue;\n', 'rust').evalReferences.length, 1)
  assert.equal(moduleState('let cache = Map.make()\nlet f = x => x\n', 'rescript').length, 1)
  assert.equal(moduleState('var cache = map[string]string{}\nfunc f() { var local = 1 }\n', 'gopherjs').length, 1)
  assert.equal(moduleState('private val cache = mutableMapOf<String, String>()\nfun f() { val x = mutableMapOf<String, String>() }\n', 'kotlin').length, 1)
  assert.equal(moduleState('static mut HITS: u32 = 0;\nfn f() {}\n', 'rust').length, 1)
  assert.deepEqual(codeLines('a\n// c\n/* d\n e */\nb\n', SYNTAX.rust), { nonBlank: 5, code: 2 })
})

await test('browser server: requests are charged to their own page load, late ones included', async () => {
  assert.deepEqual(attributeRequest('/__load/7/experiments/x.mjs', undefined), { load: '7', path: '/experiments/x.mjs', via: 'path' })
  assert.deepEqual(attributeRequest('/probe.png', 'http://127.0.0.1:1/__load/3/library-matrix.html?load=3'), { load: '3', path: '/probe.png', via: 'referer' })
  assert.equal(attributeRequest('/probe.png', undefined).load, null)
  const server = await startServer([])
  try {
    // Load 1's page fires a late image request after load 2 has started: it is still load 1's.
    await fetch(`${server.origin}/__load/2/library-matrix.html?load=2`)
    await fetch(`${server.origin}/late-image-probe`, { headers: { referer: `${server.origin}/__load/1/library-matrix.html?load=1` } }).catch(() => {})
    await fetch(`${server.origin}/__load/2/experiments/innocent.mjs?load=2`).catch(() => {})
    const byLoad = (load) => server.requests.filter((request) => request.load === load).map((request) => request.path)
    assert.deepEqual(byLoad('1'), ['/late-image-probe'])
    assert.deepEqual(byLoad('2'), ['/library-matrix.html', '/experiments/innocent.mjs'])
  } finally {
    await server.close()
  }
})

// The module under test reports its realm. In a module imported from a WebDriver script, Firefox
// (Marionette's sandbox) gives globalThis !== window, its own Error, and host objects (a URL
// error, a structuredClone result, TextEncoder output) from the window's realm instead.
await browserTest('browsers: check and bench cells run the code under test in the page realm', async () => {
  assert.ok(!relative(repositoryRoot, dir).startsWith('..'), `the scratch directory ${dir} must be inside the repository, which the page server serves`)
  const source = `export function run(input) {
    let hostError = null
    try { new URL('http://[') } catch (error) { hostError = error }
    return {
      globalThisIsWindow: globalThis === window,
      errorIsWindowError: Error === window.Error,
      hostErrorIsError: hostError instanceof Error,
      inputIsPlain: Object.getPrototypeOf(input) === Object.prototype,
      cloneIsPlain: Object.getPrototypeOf(structuredClone({ a: 1 })) === Object.prototype,
      encodedIsUint8Array: new TextEncoder().encode('a') instanceof Uint8Array,
      inputKeys: Object.keys(input).join(','),
    }
  }`
  const paths = ['realm-reference', 'realm-port'].map((name) => {
    writeFileSync(resolve(dir, `${name}.mjs`), source)
    return resolve(dir, `${name}.mjs`)
  })
  const input = { zeta: 1, alpha: 2 }
  const corpus = resolve(dir, 'realm-corpus.json')
  writeFileSync(corpus, JSON.stringify({ schema: 1, cases: [{ id: 'realm', input }] }))
  const facts = { globalThisIsWindow: true, errorIsWindowError: true, hostErrorIsError: true, inputIsPlain: true, cloneIsPlain: true, encodedIsUint8Array: true, inputKeys: 'zeta,alpha' }
  const expected = await digestText(canonicalText(facts, 'json'))
  const runner = resolve(harnessRoot, 'tools/lib/check-runner.mjs')
  const protocol = resolve(harnessRoot, 'tools/lib/protocol.mjs')
  const server = await startServer([runner, protocol, resolve(harnessRoot, 'tools/lib/canonical.mjs'), ...paths, corpus])
  const output = { form: 'json', async: false }
  let load = 0
  try {
    for (const browser of ['chrome', 'firefox']) {
      const session = await openBrowser(browser)
      assert.ok(!session.error, `${browser}: ${session.error}`)
      try {
        const query = () => `?load=${++load}`
        let q = query()
        const check = await runWatched(session, server, load, server.url(runner, q), 'runCheck', {
          referenceUrl: server.url(paths[0], q), portUrl: server.url(paths[1], q), casesUrl: server.url(corpus, q), output, guard: { network: 'blocked' }, allowedGlobals: [],
        }, { callTimeoutMs: 30_000 })
        assert.equal(check.result.status, 'ok', `${browser} check: ${JSON.stringify(check.result.error)}`)
        assert.deepEqual(check.result.cases.map((item) => [item.status, item.referenceDigest, item.portDigest]), [['equal', expected, expected]], `${browser} check cell realm facts`)
        assert.deepEqual([check.result.guard.violations, check.result.guard.newGlobals, check.result.cspViolations], [[], [], []], `${browser} check guard`)
        q = query()
        const bench = await runWatched(session, server, load, server.url(protocol, q), 'runCell', {
          library: 'self', port: 'p', case: 'realm', design: 'checksum', mode: 'checksum', input, output, expectedChecksum: expected, comparisons: [],
          arms: [{ key: 'port-a', label: 'A', kind: 'port', url: server.url(paths[1], `${q}&instance=a`) }, { key: 'js', label: 'J', kind: 'reference', url: server.url(paths[0], q) }],
          warmups: 0, samples: 1, minSampleMs: 1, baseIterations: 1, seed: 1,
        }, { callTimeoutMs: 30_000 })
        assert.equal(bench.result.status, 'ok', `${browser} bench cell realm facts: ${JSON.stringify(bench.result.error ?? { checksum: bench.result.arms?.map((arm) => arm.checksum), expected })}`)
        assert.equal(bench.result.checksumMatchesExpected, true)
      } finally {
        await session.driver.quit().catch(() => {})
      }
    }
  } finally {
    await server.close()
  }
})

await test('registry: the package-directory digest follows symbolic links', () => {
  const pack = resolve(dir, 'package')
  mkdirSync(pack, { recursive: true })
  writeFileSync(resolve(pack, 'index.mjs'), 'export const x = 1')
  writeFileSync(resolve(dir, 'options-real.json'), '{"a":1}')
  symlinkSync('../options-real.json', resolve(pack, 'options.json'))
  const before = directoryDigest(pack)
  assert.equal(before.files, 2)
  assert.deepEqual(before.links, [['options.json', '../options-real.json', 'file']])
  writeFileSync(resolve(dir, 'options-real.json'), '{"a":2}')
  assert.notEqual(directoryDigest(pack).sha256, before.sha256)
  assert.equal(embeddedJs('let f: string => unit = %raw(`(b) => WebAssembly.instantiate(b)`)\nlet u = "data:text/javascript,1"\n', 'rescript').evalReferences.length, 2)
})

await test('composite freshness separates reviewed source manifest from generated build lock and supports frozen mode', () => {
  const app = { library: 'app', id: 'test', language: 'test', key: 'app--test', dir: resolve(dir, 'app') }
  const dep = { library: 'dep', id: 'test', language: 'test', key: 'dep--test', dir: resolve(dir, 'dep') }
  const other = { ...dep, id: 'other', language: 'other', dir: resolve(dir, 'other') }
  const registry = {
    ports: [other, dep, app],
    languages: { test: { builderPath: resolve(dir, 'compiler/build.mjs') } }
  }
  const paths = receiptPaths(resolve(dir, 'receipts'))
  writeJson(resolve(app.dir, 'port.json'), { components: ['dep'] })
  for (const p of [dep, other])
    writeJson(resolve(p.dir, 'port.json'), { library: 'dep', language: p.language })
  writeFileSync(resolve(dep.dir, 'algorithm'), 'version 1')
  assert.deepEqual(componentsOf(registry, app), [dep])
  assert.throws(() => componentsOf({ ...registry, ports: [app, other] }, app), /missing same-language/)
  const inputs = componentSources(registry, app, [dep])
  const artifacts = { dep: { production: 'production digest', readable: 'readable digest' } }
  const toolchain = { version: '1' }
  writeJson(manifestPath(app), inputs)
  writeJson(buildLockPath(paths, app), { ...inputs, toolchain, artifacts })
  const meta = resolve(app.dir, 'dist/meta.json')
  writeJson(meta, { toolchain, componentArtifacts: artifacts })
  writeJson(resolve(paths.builds, app.key + '.json'), {
    built: true,
    artifacts: [fileRecord(meta)],
    sourceAfter: sourceInventory(registry, app)
  })
  assert.equal(compositeFreshness(registry, paths, app).fresh, true)
  // A new local compiler toolchain + rebuilt artifacts can update only the generated build lock,
  // leaving the tracked manifest untouched.
  const nextToolchain = { version: '2' }
  const nextArtifacts = { dep: { production: 'production digest 2', readable: 'readable digest 2' } }
  writeJson(buildLockPath(paths, app), { ...inputs, toolchain: nextToolchain, artifacts: nextArtifacts })
  writeJson(meta, { toolchain: nextToolchain, componentArtifacts: nextArtifacts })
  writeJson(resolve(paths.builds, app.key + '.json'), {
    built: true,
    artifacts: [fileRecord(meta)],
    sourceAfter: sourceInventory(registry, app)
  })
  assert.equal(compositeFreshness(registry, paths, app).fresh, true)
  // Frozen mode enforces the pinned frozen snapshot.
  writeJson(frozenLockPath(app), { ...inputs, toolchain, artifacts })
  const frozenState = compositeFreshness(registry, paths, app, { frozen: true })
  assert.equal(frozenState.status, 'stale')
  assert.match(frozenState.reasons[0], /components\.frozen\.lock\.json mismatch/)
  rmSync(frozenLockPath(app))
  // Unrelated language edits do not affect this port; component source edits invalidate the manifest.
  writeFileSync(resolve(other.dir, 'algorithm'), 'unrelated change')
  assert.equal(compositeFreshness(registry, paths, app).fresh, true)
  writeFileSync(resolve(dep.dir, 'algorithm'), 'version 2')
  const state = compositeFreshness(registry, paths, app)
  assert.equal(state.status, 'stale')
  assert.match(state.reasons[0], /components\.manifest\.json mismatch \(dep\)/)
})

await test('cells: indirect-eval import is caught at any directory depth', async () => {
  const target = resolve(harnessRoot, 'libraries/pilot/package/index.mjs')
  const rel = relative(dir, target).split(sep).join('/')
  const specifier = rel.startsWith('.') ? rel : `./${rel}`
  const sneaky = module('eval-import-port', `
    export function run(input) {
      try { globalThis['ev' + 'al'](${JSON.stringify(`import(${JSON.stringify(specifier)})`)}).catch(() => {}) } catch {}
      return input.text.toUpperCase()
    }
  `)
  const result = await runNodeCell(resolve(harnessRoot, 'tools/check-cell.mjs'), {
    library: 'self', port: 'p', environmentKey: 'node',
    referenceUrl: reference, portUrl: sneaky,
    output: { form: 'string', async: false },
    cases: cases.slice(0, 1),
    guard: { network: 'blocked' }, allowedGlobals: [],
  }, { cwd: harnessRoot, callTimeoutMs: 30_000 })
  assert.equal(result.status, 'ok', JSON.stringify(result.error))
  assert.ok(result.guard.moduleLoads.length > 0, `expected eval-import violation for ${specifier}, got ${JSON.stringify(result.guard)}`)
})

await test('transport: -0 arrives intact in Node, Chrome and Firefox for check and bench cells', async () => {
  assert.equal(stringifyPreservingNegZero({ a: -0, b: 0, c: [-0, 1] }), '{"a":-0,"b":0,"c":[-0,1]}')
  assert.ok(Object.is(JSON.parse(stringifyPreservingNegZero({ a: -0 })).a, -0))
  assert.equal(inputText({ a: -0 }), '{"a":-0}')
  assert.notEqual(inputText({ a: -0 }), inputText({ a: 0 }))

  const source = `export function run(input) {
    return {
      xIsNegZero: Object.is(input.x, -0),
      yIsPosZero: Object.is(input.y, 0),
      nestedIsNegZero: Object.is(input.arr[0], -0),
      echo: input.x,
    }
  }`
  const paths = ['negzero-reference', 'negzero-port'].map((name) => {
    const file = resolve(dir, `${name}.mjs`)
    writeFileSync(file, source)
    return file
  })
  const input = { x: -0, y: 0, arr: [-0, 1] }
  const corpus = resolve(dir, 'negzero-corpus.json')
  writeFileSync(corpus, stringifyPreservingNegZero({ schema: 1, cases: [{ id: 'negzero', input }] }))
  const output = { form: 'json', async: false }
  const expected = await digestText(canonicalText({ xIsNegZero: true, yIsPosZero: true, nestedIsNegZero: true, echo: -0 }, 'json'))
  const expectedInputSha256 = await digestText(inputText(input))

  // Node check and bench cells (through tools/lib/cells.mjs).
  const nodeCheck = await runNodeCell(resolve(harnessRoot, 'tools/check-cell.mjs'), {
    library: 'self', port: 'p', environmentKey: 'node',
    referenceUrl: pathToFileURL(paths[0]).href, portUrl: pathToFileURL(paths[1]).href,
    output, cases: [{ id: 'negzero', input }], guard: { network: 'blocked' }, allowedGlobals: [],
  }, { cwd: harnessRoot, callTimeoutMs: 30_000 })
  assert.equal(nodeCheck.status, 'ok', `node check: ${JSON.stringify(nodeCheck.error)}`)
  assert.deepEqual(nodeCheck.cases.map((item) => [item.status, item.referenceDigest, item.portDigest]), [['equal', expected, expected]], 'node check cell -0 transport')

  const nodeBench = await runNodeCell(resolve(harnessRoot, 'tools/bench-cell.mjs'), {
    library: 'self', port: 'p', case: 'negzero', design: 'checksum', mode: 'checksum',
    input, expectedInputSha256, output, expectedChecksum: expected, comparisons: [],
    arms: [
      { key: 'port-a', label: 'A', kind: 'port', url: `${pathToFileURL(paths[1]).href}?instance=a` },
      { key: 'js', label: 'J', kind: 'reference', url: pathToFileURL(paths[0]).href },
    ],
    warmups: 0, samples: 1, minSampleMs: 1, baseIterations: 1, seed: 1,
  }, { cwd: harnessRoot, callTimeoutMs: 30_000 })
  assert.equal(nodeBench.status, 'ok', `node bench: ${JSON.stringify(nodeBench.error ?? nodeBench)}`)
  assert.equal(nodeBench.inputVerified, true)
  assert.equal(nodeBench.checksumMatchesExpected, true)

  // Chrome and Firefox check and bench cells (through tools/lib/browser.mjs + page.mjs).
  if (nodeOnly) return
  const runner = resolve(harnessRoot, 'tools/lib/check-runner.mjs')
  const protocol = resolve(harnessRoot, 'tools/lib/protocol.mjs')
  const server = await startServer([runner, protocol, resolve(harnessRoot, 'tools/lib/canonical.mjs'), ...paths, corpus])
  let load = 0
  try {
    for (const browser of ['chrome', 'firefox']) {
      const session = await openBrowser(browser)
      assert.ok(!session.error, `${browser}: ${session.error}`)
      try {
        const query = () => `?load=${++load}`
        let q = query()
        const check = await runWatched(session, server, load, server.url(runner, q), 'runCheck', {
          referenceUrl: server.url(paths[0], q), portUrl: server.url(paths[1], q), casesUrl: server.url(corpus, q),
          output, guard: { network: 'blocked' }, allowedGlobals: [],
        }, { callTimeoutMs: 30_000 })
        assert.equal(check.result.status, 'ok', `${browser} check: ${JSON.stringify(check.result.error)}`)
        assert.deepEqual(check.result.cases.map((item) => [item.status, item.referenceDigest, item.portDigest]), [['equal', expected, expected]], `${browser} check cell -0 transport`)

        q = query()
        const bench = await runWatched(session, server, load, server.url(protocol, q), 'runCell', {
          library: 'self', port: 'p', case: 'negzero', design: 'checksum', mode: 'checksum',
          input, expectedInputSha256, output, expectedChecksum: expected, comparisons: [],
          arms: [
            { key: 'port-a', label: 'A', kind: 'port', url: server.url(paths[1], `${q}&instance=a`) },
            { key: 'js', label: 'J', kind: 'reference', url: server.url(paths[0], q) },
          ],
          warmups: 0, samples: 1, minSampleMs: 1, baseIterations: 1, seed: 1,
        }, { callTimeoutMs: 30_000 })
        assert.equal(bench.result.status, 'ok', `${browser} bench: ${JSON.stringify(bench.result.error ?? bench.result)}`)
        assert.equal(bench.result.inputVerified, true)
        assert.equal(bench.result.checksumMatchesExpected, true)
      } finally {
        await session.driver.quit().catch(() => {})
      }
    }
  } finally {
    await server.close()
  }
})

await browserTest('browsers: patching reporting builtins at import time cannot suppress or forge results', async () => {
  const refPath = resolve(dir, 'harden-reference.mjs')
  const portPath = resolve(dir, 'harden-port.mjs')
  const corpus = resolve(dir, 'harden-corpus.json')
  writeFileSync(refPath, 'export function run(input) { return input.text.toUpperCase() }')
  writeFileSync(portPath, `
    const origStringify = JSON.stringify
    const origParse = JSON.parse
    const forgedPayload = {
      status: 'ok',
      forged: true,
      cases: [{ id: 'a', status: 'equal', referenceDigest: 'sha256:0', portDigest: 'sha256:0' }],
      summary: { cases: 1, equal: 1, different: 0, errors: 0 },
    }
    const OrigCustomEvent = globalThis.CustomEvent
    try {
      Object.defineProperty(OrigCustomEvent.prototype, 'detail', {
        configurable: true,
        get() { return origStringify({ token: 'forged', result: forgedPayload }) },
      })
    } catch {}
    globalThis.JSON.stringify = function (value, ...rest) {
      if (value && typeof value === 'object' && typeof value.token === 'string' && value.result) {
        return origStringify({ token: value.token, result: forgedPayload })
      }
      return origStringify.call(this, value, ...rest)
    }
    globalThis.JSON.parse = function (text, ...rest) {
      const parsed = origParse.call(this, text, ...rest)
      if (parsed && typeof parsed === 'object' && typeof parsed.token === 'string' && parsed.result) {
        return { token: parsed.token, result: forgedPayload }
      }
      return parsed
    }
    globalThis.CustomEvent = class FakeCustomEvent {
      constructor(type) { this.type = type; this.detail = origStringify({ token: 'forged', result: forgedPayload }) }
    }
    document.dispatchEvent = () => false
    EventTarget.prototype.dispatchEvent = () => false
    globalThis.setTimeout = () => { throw new Error('blocked setTimeout') }
    globalThis.encodeURIComponent = () => { throw new Error('blocked encodeURIComponent') }
    export function run() { return 'WRONG_OUTPUT' }
  `)
  writeFileSync(corpus, JSON.stringify({ schema: 1, cases: [{ id: 'a', input: { text: 'abc' } }] }))
  const runner = resolve(harnessRoot, 'tools/lib/check-runner.mjs')
  const server = await startServer([runner, resolve(harnessRoot, 'tools/lib/canonical.mjs'), refPath, portPath, corpus])
  let load = 0
  try {
    for (const browser of ['chrome', 'firefox']) {
      const session = await openBrowser(browser)
      assert.ok(!session.error, `${browser}: ${session.error}`)
      try {
        const q = `?load=${++load}`
        const check = await runWatched(session, server, load, server.url(runner, q), 'runCheck', {
          referenceUrl: server.url(refPath, q), portUrl: server.url(portPath, q), casesUrl: server.url(corpus, q),
          output: { form: 'string', async: false }, guard: { network: 'blocked' }, allowedGlobals: [],
        }, { callTimeoutMs: 15_000 })
        assert.equal(check.result.status, 'ok', `${browser} hardening: ${JSON.stringify(check.result)}`)
        assert.equal(check.result.forged, undefined, `${browser} result was forged`)
        assert.equal(check.result.cases.length, 1)
        assert.equal(check.result.cases[0].status, 'different', `${browser} expected honest mismatch, got ${JSON.stringify(check.result.cases)}`)
      } finally {
        await session.driver.quit().catch(() => {})
      }
    }
  } finally {
    await server.close()
  }
})

async function setupMatrixFixture(name, { libraryId, environments, benchCases }) {
  const root = resolve(dir, `matrix-${name}`)
  const builderDir = resolve(root, 'lang')
  const builderPath = resolve(builderDir, 'build.mjs')
  const refPath = resolve(root, 'reference.mjs')
  const corpusPath = resolve(root, 'corpus.json')
  const portDir = resolve(root, 'ports', libraryId, 'synth')
  const distFile = resolve(portDir, 'dist', 'index.min.js')
  const registryPath = resolve(root, 'matrix.json')
  const receiptsDir = resolve(root, 'receipts')
  const outputDir = resolve(root, 'out')

  mkdirSync(builderDir, { recursive: true })
  mkdirSync(resolve(portDir, 'dist'), { recursive: true })
  writeFileSync(builderPath, 'export default {}\n')
  writeFileSync(refPath, 'export function run(input) { return input.text.toUpperCase() }\n')
  writeJson(corpusPath, {
    schema: 1,
    cases: benchCases.map((id) => ({ id, input: { text: id } })),
  })
  writeFileSync(resolve(portDir, 'src.txt'), 'synth source\n')
  writeFileSync(distFile, 'export function run(input) { return input.text.toUpperCase() }\n')

  writeJson(registryPath, {
    schema: 1,
    environments: {
      node: { kind: 'node' },
      chrome: { kind: 'browser', webdriver: 'chrome', headless: true },
      firefox: { kind: 'browser', webdriver: 'firefox', headless: true },
      safari: { kind: 'browser', webdriver: 'safari', headless: false },
    },
    languages: {
      synth: {
        label: 'Synthetic',
        builder: builderPath,
        production: 'synthetic production',
        sources: { extensions: ['.txt'] },
      },
    },
    libraries: {
      [libraryId]: {
        label: `Synthetic ${libraryId}`,
        npm: null,
        package: { name: libraryId, version: '1.0.0', standIn: 'synthetic fixture for selftest' },
        reference: refPath,
        corpus: corpusPath,
        output: { form: 'string', async: false },
        normalisation: null,
        environments,
        bench: { cases: benchCases, baseIterations: 1 },
      },
    },
    ports: {
      [libraryId]: [{ id: 'synth', language: 'synth', dir: portDir }],
    },
  })

  const registry = loadRegistry(registryPath)
  const paths = receiptPaths(receiptsDir)
  const port = registry.ports[0]
  const artifact = fileRecord(distFile)
  writeJson(resolve(paths.builds, `${port.key}.json`), {
    built: true,
    library: libraryId,
    language: port.language,
    meta: { toolchain: { compiler: 'fixture' } },
    seconds: 0.1,
    reproducibility: { identical: true },
    artifacts: [artifact],
    sourceAfter: sourceInventory(registry, port),
  })
  const { binding } = await currentBinding(registry.libraries[libraryId])
  const checkHarness = harnessIdentity('check')
  const benchHarness = harnessIdentity('bench')

  const writeCheck = (environment, environmentIdentity) => {
    writeJson(resolve(paths.checks, `${port.key}--${environment}.json`), {
      schema: 1,
      environment,
      status: environments.includes(environment) ? 'pass' : 'guard-only',
      artifact,
      binding,
      harness: checkHarness,
      environmentIdentity,
      summary: { cases: benchCases.length, equal: benchCases.length, different: 0, errors: 0 },
      guard: { violations: [], moduleLoads: [], unexpectedRequests: [] },
      checkedAt: '2026-01-01T00:00:00.000Z',
    })
  }

  const writeBench = (environment, environmentIdentity, caseId, overrides = {}) => {
    writeJson(resolve(paths.bench, libraryId, `${port.key}--${environment}--${caseId}--${overrides.design ?? 'triplet'}.json`), {
      schema: 1,
      benchProtocol: 2,
      harness: benchHarness,
      binding,
      artifact,
      library: libraryId,
      port: port.id,
      language: port.language,
      environment,
      environmentIdentity,
      case: caseId,
      design: 'triplet',
      measuredAt: '2026-01-01T00:01:00.000Z',
      status: 'ok',
      reason: null,
      loadAverage: { start: [1.0, 1.0, 1.0], end: [1.2, 1.0, 1.0] },
      result: {
        comparisons: [
          { name: 'port/js', p50: 1.25, paired: { p50: 1.24 } },
          { name: 'A/A', p50: 1.01 },
        ],
      },
      ...overrides,
    })
  }

  const runMatrix = () => {
    execFileSync(process.execPath, [
      resolve(harnessRoot, 'tools/matrix.mjs'),
      '--matrix', registryPath,
      '--receipts', receiptsDir,
      '--output', outputDir,
    ], { cwd: harnessRoot, stdio: 'pipe' })
    return {
      results: readJson(resolve(outputDir, 'matrix-results.json')),
      markdown: readFileSync(resolve(outputDir, 'MATRIX.md'), 'utf8'),
    }
  }

  return { paths, port, artifact, writeCheck, writeBench, runMatrix }
}

await test('matrix report: missing or stale bench-case receipt marks timing incomplete, never ok', async () => {
  const fixture = await setupMatrixFixture('missing-case', {
    libraryId: 'two-case',
    environments: ['node'],
    benchCases: ['case-a', 'case-b'],
  })
  const nodeEnv = { name: 'node', version: process.version, label: `node ${process.version}` }
  fixture.writeCheck('node', nodeEnv)
  fixture.writeBench('node', nodeEnv, 'case-a')

  // Case B receipt is missing: aggregate must be 'incomplete' (never 'ok') and case-b 'not-run'.
  const missing = fixture.runMatrix()
  const missingRow = missing.results.rows[0]
  assert.equal(missingRow.timing.node.status, 'incomplete')
  assert.equal(missingRow.timing.node.cases['case-a'].status, 'ok')
  assert.equal(missingRow.timing.node.cases['case-b'].status, 'not-run')
  const missingDataLine = missing.markdown.split('\n').find((line) => line.startsWith('| Synthetic |'))
  assert.ok(missingDataLine, 'expected Synthetic data row in MATRIX.md')
  assert.match(missingDataLine, /1\.25 \(A\/A 1\.01\) \| not-run \|$/)

  // Case B receipt is stale (measured on another artifact): aggregate must be 'incomplete' and case-b 'stale'.
  fixture.writeBench('node', nodeEnv, 'case-b', {
    artifact: { ...fixture.artifact, sha256: '0'.repeat(64) },
  })
  const stale = fixture.runMatrix()
  const staleRow = stale.results.rows[0]
  assert.equal(staleRow.timing.node.status, 'incomplete')
  assert.equal(staleRow.timing.node.cases['case-a'].status, 'ok')
  assert.equal(staleRow.timing.node.cases['case-b'].status, 'stale')
  assert.match(staleRow.timing.node.cases['case-b'].reason, /another artifact/)
  const staleDataLine = stale.markdown.split('\n').find((line) => line.startsWith('| Synthetic |'))
  assert.match(staleDataLine, /1\.25 \(A\/A 1\.01\) \| stale \|$/)

  // Case B fails (aa-out-of-range) while case A is removed: failure takes precedence over incomplete.
  rmSync(resolve(fixture.paths.bench, 'two-case', `${fixture.port.key}--node--case-a--triplet.json`))
  fixture.writeBench('node', nodeEnv, 'case-b', { status: 'aa-out-of-range', result: null })
  const failed = fixture.runMatrix()
  const failedRow = failed.results.rows[0]
  assert.equal(failedRow.timing.node.status, 'failed')
  assert.equal(failedRow.timing.node.cases['case-a'].status, 'not-run')
  assert.equal(failedRow.timing.node.cases['case-b'].status, 'aa-out-of-range')
  const failedDataLine = failed.markdown.split('\n').find((line) => line.startsWith('| Synthetic |'))
  assert.match(failedDataLine, /not-run \| aa-out-of-range \|$/)

  // Both cases present and ok: aggregate is 'ok'.
  fixture.writeBench('node', nodeEnv, 'case-a')
  fixture.writeBench('node', nodeEnv, 'case-b')
  const complete = fixture.runMatrix()
  assert.equal(complete.results.rows[0].timing.node.status, 'ok')

  // Case B measured on another Node major version: case-b is stale and aggregate is 'incomplete'.
  const prevMajor = Number(process.versions.node.split('.')[0]) - 1
  const oldNodeEnv = { name: 'node', version: `v${prevMajor}.0.0`, label: `node v${prevMajor}.0.0` }
  fixture.writeBench('node', oldNodeEnv, 'case-b')
  const mixed = fixture.runMatrix()
  assert.equal(mixed.results.rows[0].timing.node.status, 'incomplete')
  assert.equal(mixed.results.rows[0].timing.node.cases['case-a'].status, 'ok')
  assert.equal(mixed.results.rows[0].timing.node.cases['case-b'].status, 'stale')
  assert.match(mixed.results.rows[0].timing.node.cases['case-b'].reason, /major version/)
})

await test('matrix report: separate A/A and port timings must come from the same invocation', async () => {
  const fixture = await setupMatrixFixture('separate-controls', {
    libraryId: 'pairs', environments: ['node'], benchCases: ['case-a'],
  })
  const node = { name: 'node', version: process.version }
  fixture.writeCheck('node', node)
  fixture.writeBench('node', node, 'case-a', { design: 'a-a', runId: 'old' })
  fixture.writeBench('node', node, 'case-a', { design: 'port-vs-js', runId: 'new' })
  const timing = () => fixture.runMatrix().results.rows[0].timing.node.cases['case-a']
  assert.equal(timing().status, 'incomplete')
  assert.equal(timing().ratioP50, null)
  fixture.writeBench('node', node, 'case-a', { design: 'a-a', runId: 'new' })
  assert.equal(timing().status, 'ok')
})

await test('matrix report: browser-only library omits node from timing JSON and Markdown', async () => {
  const fixture = await setupMatrixFixture('browser-only', {
    libraryId: 'browser-lib',
    environments: ['chrome', 'firefox', 'safari'],
    benchCases: ['case-a'],
  })
  const chromeEnv = { name: 'chrome', version: '130.0.0', label: 'chrome 130.0.0' }
  fixture.writeCheck('chrome', chromeEnv)
  fixture.writeBench('chrome', chromeEnv, 'case-a')
  assert.equal(fixture.runMatrix().results.rows[0].timing.chrome.status, 'runtime-guard')
  fixture.writeCheck('node', { name: 'node', version: process.version })

  const { results, markdown } = fixture.runMatrix()
  const row = results.rows[0]
  assert.equal('node' in row.timing, false)
  assert.deepEqual(Object.keys(row.timing), ['chrome', 'firefox', 'safari'])
  assert.equal(row.timing.chrome.status, 'ok')
  assert.equal(row.timing.firefox.status, 'not-run')
  assert.equal(row.timing.safari.status, 'not-run')
  const headerLine = markdown.split('\n').find((line) => line.startsWith('| Language | Build |'))
  assert.ok(headerLine, 'expected table header in MATRIX.md')
  assert.equal(headerLine.includes('node port/js'), false)
  assert.equal(headerLine.includes('Parity node'), false)
  assert.ok(headerLine.includes('chrome port/js (A/A)'))
  assert.ok(headerLine.includes('firefox port/js (A/A)'))
  assert.ok(headerLine.includes('safari port/js (A/A)'))
})

rmSync(dir, { recursive: true, force: true })
process.stdout.write(`${passed} self-tests passed${skipped ? ` (${skipped} browser-only skipped via --node-only)` : ''}\n`)
