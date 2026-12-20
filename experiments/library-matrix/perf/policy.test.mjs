import assert from 'node:assert/strict'
import { test } from 'node:test'
import { confirm, evaluate, samples } from './policy.mjs'

function times(factor = 1) {
  const series = scale => Array.from({ length: samples }, (_, i) => (i % 2 ? 100 : 2) * scale)
  return { current: series(factor), repeat: series(factor), baseline: series(1), control: series(1),
    npm: series(2), bundled: series(1.8) }
}

test('paired ratios tolerate host speed changes, modest drift and isolated stalls', () => {
  const data = times(1.08)
  data.current[1] *= 100
  assert.equal(evaluate(data).status, 'pass')
  assert.equal(evaluate(data).ratio, 1.08)
  assert.equal(evaluate(data).js.npm, 0.54)
})

test('a repeatable regression blocks even when Mires beats both JS controls', async () => {
  const result = await confirm(() => times(1.3))
  assert.equal(result.status, 'regression')
  assert.equal(result.attempts.length, 2)
})

test('repeat suspect trials and refuse unresolved noise in either build', async () => {
  for (const key of ['current', 'control']) {
    const noisy = { ...times(), [key]: times(1.4).current }
    assert.equal((await confirm(() => noisy)).status, 'inconclusive')
    assert.equal((await confirm(i => i === 1 ? noisy : times(1.2))).status, 'regression')
    assert.equal((await confirm(i => i ? times() : noisy)).status, 'pass')
  }
  assert.equal((await confirm(i => i ? times() : times(1.3))).status, 'pass')
  // Extra attempts recover from transient noisy bursts without loosening regression rules.
  const recovered = await confirm(i => i < 3 ? { ...times(), current: times(1.4).current } : times(), { maxAttempts: 5 })
  assert.equal(recovered.status, 'pass')
  assert.equal(recovered.attempts.length, 4)
  const regressedAfterNoise = await confirm(
    i => i < 2 ? { ...times(), control: times(1.4).current } : times(1.25),
    { maxAttempts: 5 },
  )
  assert.equal(regressedAfterNoise.status, 'regression')
  assert.equal(regressedAfterNoise.attempts.length, 4)
})

test('broken inputs and failed measurements never get retried as noise', async () => {
  for (const value of [0, -1, NaN, Infinity, undefined]) {
    const data = times()
    data.baseline[3] = value
    assert.throws(() => evaluate(data), /Invalid timing/)
  }
  assert.throws(() => evaluate({ ...times(), repeat: [] }))
  await assert.rejects(confirm(() => { throw Error('parity') }), /parity/)
})
