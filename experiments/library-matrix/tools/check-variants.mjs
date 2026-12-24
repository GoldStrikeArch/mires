// Exercise the timed inputs even when no performance measurements are requested.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { openBrowser, runWatched, startServer } from './lib/browser.mjs'
import { inputText } from './lib/canonical.mjs'
import { runCheck } from './lib/check-runner.mjs'
import { currentBinding, harnessRoot, loadCorpus, loadRegistry, repositoryRoot } from './lib/registry.mjs'

const [libraryId, language, environment] = process.argv.slice(2)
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
const config = { cases, output: library.output, guard: library.runtimeGuard,
  allowedGlobals: registry.languages[port.language].runtimeGlobals }
const artifact = resolve(port.dir, 'dist/index.min.js')
const engine = environment ?? (library.environments.includes('node') ? 'node' : 'chrome')
assert(library.environments.includes(engine), 'Unsupported check environment')
let result
if (engine === 'node') {
  result = await runCheck({ ...config, referenceUrl: url(library.referencePath), portUrl: url(artifact),
    normalisationUrl: library.normalisationPath && url(library.normalisationPath) })
} else {
  const { identity } = await currentBinding(library)
  assert.deepEqual(identity.errors, [])
  const runner = resolve(harnessRoot, 'tools/lib/check-runner.mjs')
  const files = [...identity.modules, ...identity.normalisationModules].map(m => resolve(repositoryRoot, m.path))
  const server = await startServer([...files, runner, artifact, resolve(harnessRoot, 'tools/lib/canonical.mjs')])
  const link = path => server.url(path, '?load=1')
  let session
  try {
    session = await openBrowser(registry.environments[engine].webdriver, { server })
    if (session.error) throw Error(session.error)
    const reply = await runWatched(session, server, 1, link(runner), 'runCheck', {
      ...config, referenceUrl: link(library.referencePath), portUrl: link(artifact),
      normalisationUrl: library.normalisationPath && link(library.normalisationPath),
    }, { callTimeoutMs: 120000 })
    result = reply.result
    assert.deepEqual(result.cspViolations ?? [], [])
  } finally {
    await session?.driver?.quit()
    await server.close()
  }
}
assert.equal(result.status, 'ok', result.error?.message)
assert.deepEqual(result.guard.violations, [])
assert.deepEqual(result.guard.newGlobals, [])
assert.equal(result.cases.length, cases.length)
for (const item of result.cases) {
  assert(item.referenceDigest && item.status === 'equal', `${port.key}: ${JSON.stringify(item)}`)
}
console.log(`${port.key}: ${cases.length} generated variants passed`)
