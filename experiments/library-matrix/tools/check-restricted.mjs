// Differential check of the same-scope JavaScript controls, independently of timing.
// The first command-line argument selects the engine, as in tools/bench.mjs.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { inputText } from './lib/canonical.mjs'
import { openBrowser, runWatched, startServer } from './lib/browser.mjs'
import { currentBinding, harnessRoot, loadRegistry, moduleGraph, repositoryRoot } from './lib/registry.mjs'
import { runCheck } from './lib/check-runner.mjs'

const engine = process.argv[2] ?? 'chrome'
const registry = loadRegistry()
assert(registry.environments[engine], 'Unknown engine')
const runner = resolve(harnessRoot, 'tools/lib/check-runner.mjs')
const files = new Set([runner, resolve(harnessRoot, 'tools/lib/canonical.mjs')])
const probes = []
for (const library of Object.values(registry.libraries)) {
  if (!library.bench?.restricted || !library.environments.includes(engine)) continue
  const candidate = resolve(harnessRoot, library.bench.restricted)
  const graph = await moduleGraph(candidate)
  const { corpus, identity } = await currentBinding(library)
  assert.deepEqual([...graph.errors, ...identity.errors], [])
  for (const m of [...graph.modules, ...identity.modules]) files.add(resolve(repositoryRoot, m.path))
  const { variant } = await import(pathToFileURL(library.benchVariantPath))
  const cases = []
  for (const { id, input } of corpus.cases) {
    const seen = new Set()
    for (const k of [0, 1, 17, 319]) {
      const probe = k ? variant(structuredClone(input), k) : input
      const text = inputText(probe)
      assert(!seen.has(text), 'Repeated variant in ' + id)
      seen.add(text)
      cases.push({ id: id + '/' + k, input: probe })
    }
  }
  probes.push({ library, candidate, cases })
}
assert(probes.length)
const server = engine === 'node' ? null : await startServer([...files])
let session, load = 0
try {
  if (server) {
    session = await openBrowser(engine, { server })
    if (session.error) throw Error(session.error)
  }
  for (const { library, candidate, cases } of probes) {
    load++
    const url = file => server ? server.url(file, '?load=' + load) : pathToFileURL(file).href
    const config = { referenceUrl: url(library.referencePath), portUrl: url(candidate),
      cases, output: library.output, allowedGlobals: [], guard: { network: 'blocked' } }
    const result = server
      ? (await runWatched(session, server, load, url(runner), 'runCheck', config, { callTimeoutMs: 120000 })).result
      : await runCheck(config)
    assert.equal(result.status, 'ok', result.error?.message)
    assert.deepEqual(result.cspViolations ?? [], [])
    assert.deepEqual(result.guard.violations, [])
    assert.deepEqual(result.guard.newGlobals, [])
    assert.equal(result.cases.length, cases.length)
    for (const item of result.cases) assert(item.referenceDigest && item.status === 'equal', JSON.stringify(item))
    console.log(engine, library.id, cases.length, 'restricted JS checks passed')
  }
} finally {
  await session?.driver?.quit()
  await server?.close()
}
