import assert from 'node:assert/strict'
import { test } from 'node:test'
import { verifyReport } from './open-report.mjs'

const report = {
  status: 1,
  stdout: `test broken ... FAILED
test control ... ok
---- broken stdout ----
runtime error: capacity overflow
failures:
test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out;`,
  stderr: `error: differential check FAILED (2 mismatch(es)):
  open_bugs::broken: native=ok vs mires=FAILED
  exit status mismatch: native_ok=true vs mires_ok=false`,
}
const expected = { broken: 'capacity overflow', control: null }

test('only the expected native versus Mires differences pass', () => {
  assert.deepEqual(verifyReport(expected, report), { failed: 1, passed: 1 })
  assert.throws(() => verifyReport(expected, { ...report, status: 0 }))
  assert.throws(() => verifyReport(expected, { ...report, stderr: report.stderr.replace('native=ok', 'native=FAILED') }))
  assert.throws(() => verifyReport(expected, { ...report, stdout: report.stdout.replace('overflow', 'unrelated') }))
})

test('a single remaining failure cannot hide another fix or a missing test', () => {
  assert.throws(() => verifyReport({ ...expected, control: 'expected panic' }, report))
  assert.throws(() => verifyReport({ ...expected, missing: null }, report))
})

test('compiler and build failures are not expected test failures', () => {
  assert.throws(() => verifyReport(expected, { error: new Error('ENOENT') }), /ENOENT/)
  assert.throws(() => verifyReport(expected, { status: 1, stdout: '', stderr: 'error: build failed' }))
})
