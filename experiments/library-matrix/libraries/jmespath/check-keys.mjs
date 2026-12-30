// Run after the normal reference preparation. The opt-in matrix lives in build/
// so a port-specific diagnostic never changes the ordinary comparison.
import assert from 'node:assert/strict'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { rollup } from 'rollup'
import { runCheck } from '../../tools/lib/check-runner.mjs'
import { harnessRoot, loadRegistry, readJson, repositoryRoot } from '../../tools/lib/registry.mjs'
import { precomputeKeys } from './keys.mjs'

const lib = loadRegistry().libraries.jmespath
const facade = resolve(harnessRoot, 'node_modules/jmespath/matrix-entry.mjs')
const dir = resolve(repositoryRoot, 'build/library-matrix/jmespath-keys')
mkdirSync(dir, { recursive: true })
const file = resolve(dir, 'keyed.mjs')
const bundle = await rollup({
  input: lib.referencePath,
  plugins: [{ name: 'sort-keys', load(id) {
    if (id === facade) return precomputeKeys(readFileSync(id, 'utf8'))
  } }],
})
try {
  assert(bundle.watchFiles.includes(facade))
  await bundle.write({ file, format: 'es' })
} finally {
  await bundle.close()
}
// Keep the ordinary search workload intact. The diagnostic reuses its data
// shape and rotation, and actually exercises sort_by on every timed call.
const corpus = readJson(lib.corpusPath)
const sort = 'bench-sort-keys'
const { data: records } = corpus.cases.find(c => c.id === 'bench-search').input
corpus.cases.push({ id: sort, input: { data: records, queries: [
  'sort_by(items, &group)[*].rank', 'sort_by(items, &name)[*].rank', 'sort_by(items, &rank)[*].group',
].map(expression => ({ op: 'search', expression })) } })
const { variant } = await import(pathToFileURL(lib.benchVariantPath))
const cases = [...corpus.cases]
for (const item of corpus.cases.filter(item => lib.bench.cases.includes(item.id) || item.id === sort)) {
  for (const k of [1, 17, 319]) cases.push({ id: item.id + '/' + k, input: variant(structuredClone(item.input), k) })
}
const result = await runCheck({ cases, referenceUrl: pathToFileURL(lib.referencePath).href,
  portUrl: pathToFileURL(file).href, output: lib.output, guard: { network: 'blocked' }, allowedGlobals: [] })
assert.equal(result.status, 'ok')
assert.equal(result.cases.length, cases.length)
assert.deepEqual(result.cases.filter(c => c.status !== 'equal' || !c.referenceDigest), [])
assert.deepEqual(result.guard.violations, [])
const { run } = await import(pathToFileURL(file))
const { run: reference } = await import(pathToFileURL(lib.referencePath))
const queries = [{ op: 'search', expression: 'sort_by(@, &key)[*].id' }]
let accesses = 0
const data = Array.from({ length: 257 }, (_, id) => ({ id, get key() { accesses++; return (id * 17) % 11 } }))
const expected = reference({ data, queries })
assert(accesses > data.length)
accesses = 0
assert.deepEqual(run({ data, queries }), expected)
assert.equal(accesses, data.length)
if (process.argv.includes('--stress')) {
  const { tasks } = await import('../../stress/data.mjs')
  const { input } = tasks['sort-20k'][1]()
  const { run: elm } = await import(pathToFileURL(resolve(harnessRoot, 'ports/jmespath/elm/dist/index.min.js')))
  const output = reference(structuredClone(input))
  assert.deepEqual(run(structuredClone(input)), output)
  assert.deepEqual(elm(structuredClone(input)), output)
  console.log('sort-20k passed against npm and Elm')
}
const matrix = readJson(resolve(harnessRoot, 'matrix.json'))
const target = matrix.libraries.jmespath
target.corpus = resolve(dir, 'corpus.json')
target.bench = { ...target.bench, cases: [sort], restricted: file }
writeFileSync(target.corpus, JSON.stringify(corpus) + '\n')
writeFileSync(resolve(dir, 'matrix.json'), JSON.stringify(matrix, null, 2) + '\n')
console.log(cases.length, 'comparisons passed, one key read per element. Diagnostic matrix in', dir)
