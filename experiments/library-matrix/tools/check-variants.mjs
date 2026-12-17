// Exercise the timed inputs even when no performance measurements are requested.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { inputText } from './lib/canonical.mjs'
import { runCheck } from './lib/check-runner.mjs'
import { loadCorpus, loadRegistry } from './lib/registry.mjs'

const [libraryId, language] = process.argv.slice(2)
const registry = loadRegistry()
const library = registry.libraries[libraryId]
const port = registry.ports.find(p => p.library === libraryId && p.id === language)
const url = path => pathToFileURL(path).href
const { variant } = await import(url(library.benchVariantPath))
const corpus = loadCorpus(library)
const cases = []
for (const id of library.bench.cases) {
  const { input } = corpus.cases.find(item => item.id === id)
  const seen = new Set([inputText(input)])
  for (const k of [1, 29, 65537]) {
    const value = variant(structuredClone(input), k)
    const text = inputText(value)
    assert(!seen.has(text), `${id} repeated an input at ${k}`)
    seen.add(text)
    cases.push({ id: `${id}/${k}`, input: value })
  }
}
const result = await runCheck({
  cases, output: library.output, guard: library.runtimeGuard,
  referenceUrl: url(library.referencePath),
  portUrl: url(resolve(port.dir, 'dist/index.min.js')),
  allowedGlobals: registry.languages[language].runtimeGlobals,
  normalisationUrl: library.normalisationPath && url(library.normalisationPath),
})
assert.equal(result.status, 'ok', result.error?.message)
assert.deepEqual(result.guard.violations, [])
assert.deepEqual(result.guard.newGlobals, [])
assert.equal(result.cases.length, cases.length)
for (const item of result.cases) {
  assert(item.referenceDigest && item.status === 'equal', `${port.key}: ${JSON.stringify(item)}`)
}
console.log(`${port.key}: ${cases.length} generated variants passed`)
