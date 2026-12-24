import assert from 'node:assert/strict'
import test from 'node:test'
import { fields, instrument, instrumentCollisions, mapComparison, verifyMaps } from './lib/map-probe.mjs'

const load = source => import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'))

test('collision probes follow direct reads and local aliases, preserving evaluation order', async () => {
  const source = `
    export function run(n) {
      let i = 0, a
      const vector = { get $l() { return n + i++ } }
      return [vector.$l >= 16, (a=vector.$l, a>=16), n>=16, i]
    }
  `
  const plain = await load(source)
  const checked = await load(instrumentCollisions(source))
  assert.deepEqual(checked.run(15), plain.run(15))
  assert.deepEqual(checked.lengths, [15, 16])
  for (const bad of ['n>=16', 'a>=15', 'a>=17']) {
    assert.throws(() => instrumentCollisions(source.replace('a>=16', bad)), /threshold/)
  }
})

const virtual = 'tanstack-virtual'
const role = 'item_size_cache'
test('only active tracked maps count, including integer maps lowered into T1', async () => {
  const source = `
    const map = {c: new Uint8Array([1]), k:[40], v:[], m:0, size:1, tomb:0, s:0}
    const owner = {item_size_cache: {value:map}}
    const other = new Map([[0,1]])
    const data = owner.item_size_cache.value
    export const result = data.c[0] + data.k[0] + other.get(0)
  `
  const probed = await load(instrument(source, fields[virtual]).code)
  assert.equal(probed.result, 42)
  const stat = probed.__mapEvidence.roles[role]
  assert.equal(stat.storage, 'T1')
  assert.deepEqual(stat.accesses, { c: 1, k: 1 })
  await assert.rejects(load(instrument(source.replace('tomb:0', 'other:0'), fields[virtual]).code), /Unexpected map shape/)
})

test('native Map receivers retain identity and method binding', async () => {
  const source = `
    const map = new Map()
    const state = { slots: [], index:map }
    state.index.set(1, 7)
    export const result = state.index.get(1)
  `
  const probed = await load(instrument(source, fields.dagre).code)
  assert.equal(probed.result, 7)
  assert.deepEqual(probed.__mapEvidence.roles['OrderedMap.index'].accesses, { set: 1, get: 1 })
})

function proof(id, standard, variant) {
  const bundle = (port, storage, file) => {
    const accesses = { Map: { get: 2 }, T1: { c: 5, k: 2 }, 'mires-std': { ctrl: 1 } }[storage]
    const roles = Object.fromEntries(fields[id].map(name => [name, { storage, accesses, assignments: 1, objects: 1 }]))
    return { port, artifact: { path: port + '/dist/' + file, sha256: port + file }, roles }
  }
  const bundles = ['index.js', 'index.min.js'].flatMap(file => [
    bundle('rust', standard, file), bundle('rust-host', variant, file),
  ])
  const evidence = { schema: 2, case: 'bench-small', libraries: {
    [id]: { inputDigest: 'input', importsChanged: ['src.rs'], bundles },
  } }
  const artifactFor = (arm, file) => bundles.find(b => b.port === arm && b.artifact.path.endsWith('/' + file)).artifact
  return { bundles, evidence, artifactFor }
}

test('matched representations are controls, stale evidence cannot qualify a comparison', () => {
  for (const [id, storage] of [[virtual, 'T1'], ['react-flow', 'Map']]) {
    const { evidence, artifactFor } = proof(id, storage, storage)
    const matched = mapComparison(id, evidence, 'input', artifactFor)
    assert.equal(matched.changed, 0)
    assert.equal(mapComparison(id, evidence, 'other input', artifactFor), null)
    assert.equal(mapComparison(id, evidence, 'input', () => null), null)
    assert.equal(mapComparison(id, evidence, 'input', (...args) => ({ ...artifactFor(...args), sha256: 'old' })), null)
  }
  const { evidence, artifactFor } = proof(virtual, 'mires-std', 'Map')
  assert.equal(mapComparison(virtual, evidence, 'input', artifactFor).changed, 1)
})

test('reject missing roles, inactive maps and mismatched minified storage', () => {
  const { bundles } = proof(virtual, 'T1', 'Map')
  bundles[0].roles[role].accesses.k = 0
  assert.throws(() => verifyMaps(virtual, bundles), /Inactive/)
  bundles[0].roles = bundles[1].roles
  assert.throws(() => verifyMaps(virtual, bundles), /storage differ/)
  delete bundles[0].roles[role]
  assert.throws(() => verifyMaps(virtual, bundles), /Missing/)
})
