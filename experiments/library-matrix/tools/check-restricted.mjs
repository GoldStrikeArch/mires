// Differential check of the same-scope JavaScript controls, independently of timing.
//   node tools/check-restricted.mjs [node|chrome|firefox] [library,...] [--matched] [--stress]
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'
import { controls, matchedBundle } from './lib/matched.mjs'
import { loadCases, stressPath } from './lib/stress-inputs.mjs'
import { inputText } from './lib/canonical.mjs'
import { openBrowser, runWatched, startServer } from './lib/browser.mjs'
import { currentBinding, harnessRoot, loadRegistry, moduleGraph, repositoryRoot } from './lib/registry.mjs'
import { runCheck } from './lib/check-runner.mjs'

const { positionals, values: { matched, stress } } = parseArgs({
  options: { matched: { type: 'boolean' }, stress: { type: 'boolean' } }, allowPositionals: true,
})
assert(positionals.length <= 2, 'Expected an engine and optional comma-separated library list')
const [engine = 'chrome', selection] = positionals
const only = selection?.split(',').map(id => id.trim())
const registry = loadRegistry()
assert(registry.environments[engine], 'Unknown engine')
const runner = resolve(harnessRoot, 'tools/lib/check-runner.mjs')
const files = new Set([runner, resolve(harnessRoot, 'tools/lib/canonical.mjs')])
const probes = []
for (const library of Object.values(registry.libraries)) {
  if (!library.environments.includes(engine) || (only && !only.includes(library.id))) continue
  if (!(matched ? controls[library.id] : library.bench?.restricted)) continue
  if (stress && !stressPath(library.id)) continue
  const candidate = matched ? await matchedBundle(library) : resolve(harnessRoot, library.bench.restricted)
  const graph = await moduleGraph(candidate)
  const { corpus, identity } = await currentBinding(library)
  assert.deepEqual([...graph.errors, ...identity.errors], [])
  for (const m of [...graph.modules, ...identity.modules]) files.add(resolve(repositoryRoot, m.path))
  probes.push({ library, candidate, corpus })
}
for (const id of only ?? []) {
  if (probes.some(p => p.library.id === id)) continue
  if (stress && registry.libraries[id] && !stressPath(id)) console.log('No stress inputs for ' + id)
  else throw Error('No applicable control for ' + id + ' in ' + engine)
}
if (!probes.length) {
  console.error('No applicable JS controls in ' + engine)
  process.exit(2)
}

async function checkCases(library, corpus) {
  if (stress) {
    const tasks = await loadCases(library, 'stress', 1)
    assert(tasks.length, 'Empty stress suite for ' + library.id)
    return tasks.map(({ id, inputs }) => ({ id, input: inputs[0] }))
  }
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
  return cases
}

const server = engine === 'node' ? null : await startServer([...files])
let session, load = 0
try {
  if (server) {
    session = await openBrowser(engine, { server })
    if (session.error) throw Error(session.error)
  }
  for (const { library, candidate, corpus } of probes) {
    const cases = await checkCases(library, corpus)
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
    assert.deepEqual(result.guard.unhandled ?? [], [])
    assert.deepEqual(result.guard.referenceAccess ?? [], [])
    assert.equal(result.cases.length, cases.length)
    for (const item of result.cases) {
      // Invalid Zod schemas and unmergeable intersections intentionally throw.
      const throws = !stress && library.id === 'zod' && item.note === 'both-threw' &&
        !library.bench.cases.includes(item.id.split('/')[0])
      assert((item.referenceDigest || throws) && item.status === 'equal', JSON.stringify(item))
    }
    const label = matched ? controls[library.id].name : 'restricted JS'
    console.log(engine, library.id, cases.length, label, 'checks passed')
  }
} finally {
  try { await session?.driver?.quit() } finally { await server?.close() }
}
