import assert from 'node:assert/strict'
import { test } from 'node:test'
import { comparisonConditions, validatePairs } from './observations.mjs'

function example() {
  return {
    runs: 2,
    scenarios: ['idle'],
    records: ['upstream', 'boundary', 'boundary', 'upstream'].map((implementation, i) => ({
      implementation, scenario: 'idle', round: Math.floor(i / 2),
      metrics: { total: 12, evaluate: 1, load: 9, getImmediate: 2, hashLazy: 0 },
    })),
  }
}

test('balanced pairs may contain phases below timer resolution', () => validatePairs(example()))

test('a driver callback with no timings cannot count as an observation', () => {
  const run = example()
  delete run.records[0].metrics
  assert.throws(() => validatePairs(run), /timing metrics/)
})

test('every phase must be valid and add up to elapsed time', () => {
  for (const value of [undefined, null, NaN, Infinity, -1, 0, 10]) {
    const run = example()
    run.records[1].metrics.load = value
    assert.throws(() => validatePairs(run), /timing metrics/)
  }
})

test('a missing observation or a duplicate pair invalidates the comparison', () => {
  const run = example()
  run.records.pop()
  assert.throws(() => validatePairs(run), /Incomplete/)
  run.records.push(run.records[0])
  assert.throws(() => validatePairs(run), /Invalid browser timing pair/)
})

test('browser summaries compare the same invocation and conditions across ports', () => {
  const chrome = { ...example(), runId: 'current', browser: { name: 'chrome', version: '159' }, warmups: 4 }
  const firefox = { ...chrome, browser: { name: 'firefox', version: '162' } }
  assert.deepEqual(comparisonConditions([chrome, firefox]), comparisonConditions([firefox, chrome]))
  assert.notDeepEqual(comparisonConditions([chrome]), comparisonConditions([{ ...chrome, warmups: 0 }]))
  assert.throws(() => comparisonConditions([chrome, chrome]), /Duplicate/)
  assert.throws(() => comparisonConditions([chrome, { ...firefox, runId: 'old' }]), /Mixed/)
})
