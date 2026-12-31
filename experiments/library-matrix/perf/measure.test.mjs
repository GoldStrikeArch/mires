import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync, fork } from 'node:child_process'
import { once } from 'node:events'
import { mkdirSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { kernelInputs } from '../../fingerprintjs-compare/tools/kernel-inputs.mjs'
import { digestText } from '../tools/lib/canonical.mjs'
import { standard } from './measure.mjs'
import { copies, samples, warmups } from './policy.mjs'
import { verifyPortSources } from './workloads.mjs'

test('measure real modules, enforce reference parity and separate both copies', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'mires-perf-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const file = join(dir, 'example.mjs')
  writeFileSync(file, 'export const run = ({ v }) => Array.from({length: 4096}, (_, i) => i + v).at(-1)')
  const variant = join(dir, 'variant.mjs')
  writeFileSync(variant, 'export const variant = ({ v }, k) => ({ v: v + k })')
  const files = Object.fromEntries([...copies, 'npm', 'bundled'].map(k => [k, file]))
  const spec = { id: 'test', name: 'example', files, input: { v: 4 }, output: { form: 'json' },
    variant, checksum: await digestText('4099') }
  const { times, record } = await standard(spec, 17)
  assert.equal(new Set(record.arms.map(a => a.url)).size, 6)
  assert.equal(record.expectedChecksum, spec.checksum)
  assert.equal(record.calibration, 'isolated reference')
  assert.equal(record.variantPicks.length, warmups + samples)
  assert.equal(new Set(record.arms.map(a => a.challengeVariant)).size, 6)
  for (const key of Object.keys(files)) assert.equal(times[key].length, samples)
  await assert.rejects(standard({ ...spec, checksum: await digestText('0') }, 17), /Oracle disagrees/)
  files.current = join(dir, 'wrong.mjs')
  writeFileSync(files.current, 'export const run = () => 0')
  await assert.rejects(standard(spec, 17), /checksum-mismatch/)
  writeFileSync(files.current, 'export const run = () => 4099')
  await assert.rejects(standard(spec, 17), /output-mismatch/)
})

test('framework kernels calibrate against the pinned build without a JS control', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'mires-framework-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const file = join(dir, 'framework.mjs')
  writeFileSync(file, 'export const run = v => Array.from({length: 4096}, (_, i) => i + v).at(-1)')
  const files = Object.fromEntries(copies.map(key => [key, file]))
  const { record } = await standard({ id: 'test', name: 'framework', files, input: 5, output: { form: 'json' } }, 17)
  assert.equal(record.expectedChecksum, await digestText('4100'))
  assert.equal(record.expectedChecksumSource, 'isolated baseline arm')
  assert.equal(record.calibration, 'isolated reference')
  assert.equal(record.arms.length, 4)
})

test('FingerprintJS prepares independent plans for both kernels without a matrix receipt', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'mires-kernel-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const file = join(dir, 'fixture.mjs')
  writeFileSync(file, 'export const murmurX64Hash128 = (text, seed) => text.length + "/" + seed')
  const worker = fileURLToPath(new URL('../../fingerprintjs-compare/tools/kernel-worker.mjs', import.meta.url))
  const { records } = JSON.parse(execFileSync(process.execPath, [worker, file, file, 'fixture', '6', '0.001']))
  assert.deepEqual(Object.keys(records), Object.keys(kernelInputs))
  for (const [name, text] of Object.entries(kernelInputs)) {
    const cell = records[name]
    // Timing noise can reject a correct measurement on a shared runner.
    assert.ok(['ok', 'aa-out-of-range'].includes(cell.status), JSON.stringify(cell.error))
    assert.equal(cell.expectedChecksum, await digestText(JSON.stringify(text.length + '/17')))
    assert.equal(cell.checksumMatchesExpected, true)
    assert.equal(cell.inputVerified, true)
    assert.equal(new Set(cell.arms.map(a => a.challengeVariant)).size, 3)
  }
})

test('port source parity gate blocks compiler-only attribution when Rust port sources differ', t => {
  const dir = mkdtempSync(join(tmpdir(), 'mires-port-parity-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const base = join(dir, 'base')
  const head = join(dir, 'head')
  for (const root of [base, head]) {
    mkdirSync(join(root, 'experiments/library-matrix/ports/diff/rust/src'), { recursive: true })
    writeFileSync(join(root, 'experiments/library-matrix/ports/diff/rust/src/lib.rs'), 'pub fn f() -> i32 { 1 }\n')
  }
  const clean = verifyPortSources(base, head, ['diff'])
  assert.equal(clean.ok, true)
  assert.equal(clean.comparisonKind, 'compiler-only')
  writeFileSync(join(head, 'experiments/library-matrix/ports/diff/rust/src/lib.rs'), 'pub fn f() -> i32 { 2 }\n')
  assert.throws(() => verifyPortSources(base, head, ['diff']), /Rust benchmark sources changed/)
  const allowed = verifyPortSources(base, head, ['diff'], { allowPortDiff: true })
  assert.equal(allowed.ok, false)
  assert.equal(allowed.comparisonKind, 'end-to-end-port-diff')
  assert.deepEqual(allowed.diffs[0].changed, ['experiments/library-matrix/ports/diff/rust/src/lib.rs'])
})

test('stress worker validates every iteration on retries, never accepting a bad intermediate call', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'mires-stress-worker-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const workerPath = fileURLToPath(new URL('../stress/worker.mjs', import.meta.url))
  const runWorker = async (name, code, iterations) => {
    const entry = join(dir, `${name}.mjs`)
    writeFileSync(entry, code)
    const child = fork(workerPath, ['diff-block', entry, 'json', String(iterations)], { execArgv: [] })
    try {
      const msg = once(child, 'message')
      const exit = once(child, 'exit').then(([code]) => { throw Error(`worker exited ${code}`) })
      child.send(0)
      const [record] = await Promise.race([msg, exit])
      return record.outputHash
    } finally {
      child.kill()
    }
  }
  const good = 'export const run = () => [1]'
  const alternating = 'let n = 0; export const run = () => [++n % 2 ? 0 : 1]'
  assert.notEqual(await runWorker('good-1', good, 1), await runWorker('bad-1', alternating, 1))
  assert.notEqual(await runWorker('good-2', good, 2), await runWorker('bad-2', alternating, 2))
})
