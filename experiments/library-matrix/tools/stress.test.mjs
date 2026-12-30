import assert from 'node:assert/strict'
import test from 'node:test'
import { loadRegistry } from './lib/registry.mjs'
import { controls } from './lib/matched.mjs'
import { loadCases, stressPath } from './lib/stress-inputs.mjs'
import { measureStress } from './lib/stress-run.mjs'

test('matched controls have a registered parent, stress inputs and target port', async () => {
  const registry = loadRegistry()
  for (const [id, spec] of Object.entries(controls)) {
    const library = registry.libraries[id]
    assert(library.bench.restricted && stressPath(id))
    assert(registry.ports.some(port => port.library === id && port.id === spec.port))
    const tasks = await loadCases(library, 'corpus', 2)
    assert.deepEqual(tasks.map(task => task.id), library.bench.cases)
    for (const task of tasks) assert.notDeepEqual(task.inputs[0], task.inputs[1])
  }
})

const config = {
  names: ['js', 'js-again', 'restricted', 'matched', 'port'], rounds: 2, seed: 1,
  match: { name: 'matched', port: 'port' },
}
const caseData = { inputs: [1, 2] }
const observation = (duration = 900) => ({
  status: 'ok', first: 75, importMs: 15,
  rows: [{ hash: 'a', ms: [] }, { hash: 'b', ms: [duration] }],
})

function simulate(measure) {
  // Two calls per input during the probe. This long case needs only one
  // cycle in a measured arm, so only input two has a warm observation.
  return measureStress(caseData, config, (name, cycles) => {
    if (cycles === 1) return measure(name)
    assert.equal(name, 'js')
    return { ...observation(), rows: [{ hash: 'a', ms: [900] }, { hash: 'b', ms: [900, 900] }] }
  })
}

test('npm stays the oracle when comparing a port with the extra control', async () => {
  const row = await simulate(name => observation(name === 'matched' ? 450 : 900))
  assert.equal(row.arms.port.ratio, 1)
  assert.equal(row.arms.port.matchedRatios.matched, 2)
  assert.equal(row.arms.port.importAndFirstMs, 90)
  assert.equal(row.arms.restricted.matchedRatios, undefined)
  for (const order of row.orders) assert.deepEqual(new Set(order), new Set(config.names))
})

test('a mismatching corpus digest stops timing at the probe', async () => {
  const probe = { ...observation(), rows: [{ hash: 'a', ms: [1] }, { hash: 'b', ms: [1, 1] }] }
  await assert.rejects(measureStress(caseData, { ...config, digest: 'stale' }, () => probe), /differs from its corpus/)
})

test('a partial timed npm arm suppresses every ratio after a successful probe', async () => {
  let calls = 0
  const row = await simulate(name => name === 'js' && ++calls === 2 ? { status: 'budget' } : observation())
  assert.equal(row.arms.js.status, 'budget')
  for (const arm of Object.values(row.arms)) {
    for (const metric of ['ratio', 'firstRatio', 'restrictedRatio', 'matchedRatios']) assert.equal(arm[metric], undefined)
  }
})

test('a noisy duplicate leaves the observations and withholds port ratios', async () => {
  const row = await simulate(name => observation(name === 'js-again' ? 1800 : 900))
  assert(row.noisy)
  assert.equal(row.duplicateRatio, 2)
  assert.equal(row.arms.port.ms, 900)
  assert.equal(row.arms.port.ratio, undefined)
  assert.equal(row.arms.port.matchedRatios, undefined)
})

test('a wrong control or a missing observation cannot supply a denominator', async () => {
  const row = await simulate(name => {
    const result = observation()
    if (name === 'matched') result.rows[0].hash = 'different'
    if (name === 'restricted') result.rows[1].ms = []
    return result
  })
  assert.equal(row.arms.matched.status, 'mismatch')
  assert.equal(row.arms.restricted.status, 'incomplete')
  assert.equal(row.arms.port.matchedRatios, undefined)
  assert.equal(row.arms.port.restrictedRatio, undefined)
  assert.equal(row.arms.port.ratio, 1)
})
