import { pathToFileURL } from 'node:url'
import { performance } from 'node:perf_hooks'
import { canonicalText } from '../tools/lib/canonical.mjs'
import { sha256 } from '../tools/lib/registry.mjs'
import { tasks } from './data.mjs'

const [name, file, form, minItersArg] = process.argv.slice(2)
const [library, load] = tasks[name]
const first = load(0)
const synthetic = first.scope.layout !== undefined
const prepared = JSON.stringify(first.input)
const mod = await import(pathToFileURL(file))
const search = library === 'minisearch'
const retained = search && first.scope.mode !== 'index'
const index = retained ? mod.createSession(first.input.options, first.input.documents) : undefined
if (retained && JSON.stringify(first.input) !== prepared) throw Error('Document changed')
const minIters = Math.max(1, Number.parseInt(minItersArg ?? '1', 10) || 1)
const iterations = Math.max(retained ? 4 : 1, minIters)
const queries = retained ? JSON.stringify(first.input.queries) : null
const initial = sha256(prepared)

process.on('message', round => {
  const original = synthetic && round ? JSON.stringify(load(round).input) : prepared
  const input = retained ? { queries: JSON.parse(queries) } : JSON.parse(original)
  let result
  const start = performance.now()
  if (retained) {
    result = Array.from({ length: iterations }, () => input.queries.map(([q, options]) => index.search(q, options)))
  } else if (search) {
    for (let k = 0; k < iterations; k++) result = mod.createSession(input.options, input.documents)
  } else {
    for (let k = 0; k < iterations; k++) result = mod.run(input)
  }
  const elapsed = (performance.now() - start) / iterations
  if (search && !retained) {
    // Validate the index with actual lookups after stopping the construction timer.
    const { documentCount, termCount } = result
    if (documentCount !== input.documents.length || !termCount) throw Error('Incomplete index')
    result = { documentCount, termCount, hits: result.search('editor', {}), prefixes: result.search('worksp', { prefix: true }) }
  }
  if (retained && result.some(batch => batch.some(hits => !hits.length))) throw Error('Empty search')
  if (library === 'jmespath' && result.some(item => !Object.hasOwn(item, 'value') || item.value == null)) throw Error('Query failed')
  if (retained ? JSON.stringify(input.queries) !== queries : JSON.stringify(input) !== original) throw Error('Input changed')
  const output = canonicalText(result, form)
  process.send({
    elapsed, iterations, inputHash: synthetic ? sha256(original) : initial, outputHash: sha256(output),
    size: Buffer.byteLength(original),
    outputBytes: retained ? Buffer.byteLength(output) / iterations : Buffer.byteLength(output),
    hits: retained ? result[0].map(a => a.length) : undefined,
    terms: search ? (index ?? result).termCount : undefined,
    scope: first.scope, rss: process.memoryUsage.rss(),
  })
})
