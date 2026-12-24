import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import { compare, sample } from './measure.mjs'

test('the CLI fails closed when artifacts are missing', t => {
  const dir = mkdtempSync(join(tmpdir(), 'matrix-crates-'))
  t.after(() => rmSync(dir, { force: true, recursive: true }))
  const result = spawnSync(process.execPath, [fileURLToPath(new URL('run.mjs', import.meta.url)), 'time', 'rstar'], {
    env: { ...process.env, MIRES_ROOT: dir }, encoding: 'utf8',
  })
  assert.equal(result.status, 1, result.stderr)
  const rows = JSON.parse(readFileSync(join(dir, 'build/library-matrix/crates/timings.json'), 'utf8'))
  assert.equal(rows.length, 3)
  for (const row of rows) {
    assert.match(row.error, /native round 1 failed/)
    for (const field of ['sameAsNpm', 'samples', 'native', 'js', 'mires']) assert.ok(!Object.hasOwn(row, field))
  }
})

test('validate warmups, measured results and signed adapter checksums', () => {
  const ticks = [0, 0, 3, 3, 5, 5, 6, 6, 10, 10, 15, 15, 15, 21, 1000]
  let calls = 0
  const result = sample(() => { calls++; return -1 }, 1, () => ticks.shift())
  assert.equal(calls, 10)
  assert.deepEqual(result, { result: 0xffffffff, ms: 3.5 })
  for (const wrong of [2, 5]) {
    let call = 0
    assert.throws(() => sample(() => Number(++call === wrong), 1), /Unstable/)
  }
  for (const invalid of [NaN, undefined, 0x100000000, 1.5]) assert.throws(() => sample(() => invalid, 1), /checksum/)
})

test('a failed sample, native mismatch or unstable process invalidates the whole size', () => {
  for (const bad of [undefined, { ms: -1, result: 1 }, { ms: Infinity, result: 1 }, { ms: 1, result: '1' }]) {
    assert.throws(() => compare(() => bad), /round 1 failed/)
  }
  assert.throws(() => compare(kind => ({ result: kind === 'mires' ? 2 : 1, ms: 1 })), /disagree/)
  let call = 0
  assert.throws(() => compare(() => ({ result: ++call === 6 ? 2 : 1, ms: 1 })), /Unstable/)
  call = 0
  assert.throws(() => compare(() => {
    if (++call === 16) throw Error('missing child')
    return { result: 1, ms: 1 }
  }), /npm round 6 failed: missing child/)
})

test('all six orders contribute to medians and npm disagreement stays visible', () => {
  const calls = { native: 0, mires: 0, npm: 0 }
  const row = compare(kind => ({ result: kind === 'npm' ? 0 : 1, ms: ++calls[kind] }))
  assert.deepEqual(calls, { native: 6, mires: 6, npm: 6 })
  assert.equal(new Set(row.samples.map(round => Object.keys(round).join(','))).size, 6)
  assert.deepEqual([row.native, row.js, row.mires], [3.5, 3.5, 3.5])
  assert.equal(row.sameAsNpm, false)
})
