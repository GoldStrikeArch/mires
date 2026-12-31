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
  const inputs = retained
    ? Array.from({ length: iterations }, () => ({ queries: JSON.parse(queries) }))
    : Array.from({ length: iterations }, () => JSON.parse(original))
  const results = new Array(iterations)
  const start = performance.now()
  if (retained) {
    for (let k = 0; k < iterations; k++) {
      results[k] = inputs[k].queries.map(([q, options]) => index.search(q, options))
    }
  } else if (search) {
    for (let k = 0; k < iterations; k++) results[k] = mod.createSession(inputs[k].options, inputs[k].documents)
  } else {
    for (let k = 0; k < iterations; k++) results[k] = mod.run(inputs[k])
  }
  const elapsed = (performance.now() - start) / iterations
  let output
  let termCount
  if (retained) {
    if (results.some(batch => batch.some(hits => !hits.length))) throw Error('Empty search')
    if (inputs.some(item => JSON.stringify(item.queries) !== queries)) throw Error('Input changed')
    output = canonicalText(results, form)
    termCount = index.termCount
  } else if (search) {
    // Validate every constructed index with actual lookups after stopping the construction timer.
    const summaries = results.map((session, k) => {
      const { documentCount, termCount: terms } = session
      if (documentCount !== inputs[k].documents.length || !terms) throw Error('Incomplete index')
      return {
        documentCount,
        termCount: terms,
        hits: session.search('editor', {}),
        prefixes: session.search('worksp', { prefix: true }),
      }
    })
    if (inputs.some(item => JSON.stringify(item) !== original)) throw Error('Input changed')
    output = summaries.map(item => canonicalText(item, form)).join('\n')
    termCount = results[0].termCount
  } else {
    if (library === 'jmespath' && results.some(batch => batch.some(item => !Object.hasOwn(item, 'value') || item.value == null))) {
      throw Error('Query failed')
    }
    if (inputs.some(item => JSON.stringify(item) !== original)) throw Error('Input changed')
    output = results.map(item => canonicalText(item, form)).join('\n')
  }
  process.send({
    elapsed, iterations, inputHash: synthetic ? sha256(original) : initial, outputHash: sha256(output),
    size: Buffer.byteLength(original),
    outputBytes: Buffer.byteLength(output) / iterations,
    hits: retained ? results[0].map(a => a.length) : undefined,
    terms: search ? termCount : undefined,
    scope: first.scope, rss: process.memoryUsage.rss(),
  })
})
