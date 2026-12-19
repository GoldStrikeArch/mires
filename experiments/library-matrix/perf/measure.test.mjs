import { test } from 'node:test'
import assert from 'node:assert/strict'
import { writeFileSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { standard } from './measure.mjs'
import { copies, samples } from './policy.mjs'

test('measure real modules, enforce reference parity and separate both copies', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'mires-perf-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const file = join(dir, 'example.mjs')
  writeFileSync(file, 'export const run = ({ v }) => Array.from({length: 4096}, (_, i) => i + v).at(-1)')
  const files = Object.fromEntries([...copies, 'npm', 'bundled'].map(k => [k, file]))
  const spec = { id: 'test', name: 'example', files, input: { v: 4 }, output: { form: 'json' } }
  const { times, record } = await standard(spec, 17)
  assert.equal(new Set(record.arms.map(a => a.url)).size, 6)
  for (const key of Object.keys(files)) assert.equal(times[key].length, samples)
  files.current = join(dir, 'wrong.mjs')
  writeFileSync(files.current, 'export const run = () => 0')
  await assert.rejects(standard(spec, 17), /checksum-mismatch/)
})
