import assert from 'node:assert/strict'
import { test } from 'node:test'
import { summarize } from './measurements.mjs'

function trial(samples = 20) {
  const orders = ['abcd', 'bdac', 'dcba', 'cadb']
  const names = { a: 'npm', b: 'rust', c: 'repeat', d: 'js' }
  const rounds = Array.from({ length: samples + 2 }, (_, i) => {
    const order = [...orders[i % 4]].map(c => names[c])
    const arms = {}
    for (const arm of order) arms[arm] = { iterations: 1, elapsed: ['rust', 'repeat'].includes(arm) ? 1 : 2,
      inputHash: 'in', outputHash: 'out' }
    return { order, arms, phase: i === 0 ? 'first' : i === 1 ? 'warmup' : 'sample' }
  })
  return { name: 'test', status: 'verified', rounds, samples, warmups: 1 }
}

test('require both controls and replicas before giving a direction', () => {
  const run = trial()
  assert.equal(summarize(run).status, 'Mires')
  for (const row of run.rounds) row.arms.js.elapsed = 0.75
  assert.equal(summarize(run).status, 'mixed')
  for (const row of run.rounds) row.arms.npm.elapsed = 0.75
  assert.equal(summarize(run).status, 'JS')
})

test('suppress noisy and smoke ratios', () => {
  const run = trial()
  for (const row of run.rounds) row.arms.repeat.elapsed = 1.5
  assert.equal(summarize(run).status, 'noisy')
  assert.equal(summarize(run).paired, undefined)
  assert.equal(summarize(trial(4)).paired, undefined)
})

test('refuse missing data, mismatches and unbalanced order', () => {
  for (const change of [
    run => run.rounds.pop(),
    run => { run.rounds[1].arms.js.outputHash = 'bad' },
    run => { run.rounds[0].arms.rust.inputHash = 'wrong' },
    run => { run.rounds[2].arms.rust.elapsed = NaN },
    run => { run.rounds[2].order = run.rounds[3].order },
  ]) {
    const run = trial()
    change(run)
    assert.throws(() => summarize(run))
  }
})
