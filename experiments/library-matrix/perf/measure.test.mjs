import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { writeFileSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { kernelInputs } from '../../fingerprintjs-compare/tools/kernel-inputs.mjs'
import { digestText } from '../tools/lib/canonical.mjs'
import { standard } from './measure.mjs'
import { copies, samples, warmups } from './policy.mjs'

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
