#!/usr/bin/env node
// Diagnostic timings for libraries with stress inputs. Keep these separate
// from the ordinary matrix results and the pinned stress/run.mjs suite.
// Each arm gets a fresh process or page on each round. The first call is
// reported separately. All outputs, including warmups, must match npm.
import { existsSync } from 'node:fs'
import { cpus, loadavg } from 'node:os'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { openBrowser, runWatched, startServer } from './lib/browser.mjs'
import { runNodeCell } from './lib/cells.mjs'
import { compositeFreshness } from './lib/composite.mjs'
import { bundledControl, controls, matchedBundle } from './lib/matched.mjs'
import { cellSeed } from './lib/protocol.mjs'
import {
  artifactOf, checkReceiptProblem, currentBinding, fileRecord, guardProblem, harnessIdentity, harnessRoot,
  integerOption, loadRegistry, majorVersion, moduleGraph, parseOptions, readJson, receiptPaths, receiptsRoot,
  repoPath, repositoryRoot, selectPorts, usageError, writeJson,
} from './lib/registry.mjs'
import { loadCases, stressPath } from './lib/stress-inputs.mjs'
import { measureStress } from './lib/stress-run.mjs'

const usage = 'usage: node tools/stress.mjs --library <id,...|all> [--language ...] [--case ...] [--suite stress|corpus] [--environment node|chrome|firefox] [--rounds N] [--inputs N] [--budget seconds] [--out file] [--matched]'
const fail = message => usageError('stress.mjs', usage, message)
const options = parseOptions(process.argv.slice(2), { tool: 'stress.mjs', usage,
  known: ['library', 'language', 'case', 'suite', 'environment', 'rounds', 'inputs', 'budget', 'out', 'matched'] })
if (!options.library) fail('--library is required')
if (options.matched !== undefined && options.matched !== true) fail('--matched takes no value')
for (const name of ['case', 'out']) if (options[name] === true) fail('--' + name + ' needs a value')
const suite = options.suite ?? 'stress'
if (!['stress', 'corpus'].includes(suite)) fail('unknown suite ' + suite)
const rounds = integerOption(options, 'rounds', 3, 1, fail)
const inputCount = integerOption(options, 'inputs', 3, 1, fail)
const budgetMs = integerOption(options, 'budget', 120, 1, fail) * 1000
const registry = loadRegistry()
const paths = receiptPaths(receiptsRoot({}))
const requestedCases = options.case?.split(',').map(id => id.trim())
const ports = selectPorts(registry, options, fail)
const libraries = [...new Set(ports.map(port => port.library))].filter(id =>
  stressPath(id) && (!options.environment || registry.libraries[id].environments.includes(options.environment)))
if (!libraries.length) fail('no workloads in the selected environment')
if (options.matched && !ports.some(p => libraries.includes(p.library) && controls[p.library]?.port === p.id)) {
  fail('no matching control for these ports')
}
const out = resolve(options.out ?? resolve(paths.root, 'stress', suite + (options.matched ? '-matched' : '') + '.json'))
const report = {
  schema: 1, suite, rounds, inputCount, startedAt: new Date().toISOString(), load: loadavg(),
  cpu: cpus()[0].model, node: process.version, registry: registry.sha256, libraries: {},
}

const checkHarness = harnessIdentity('check')
function requireParity(port, binding, environment, version, expected) {
  const state = compositeFreshness(registry, paths, port)
  if (!state.fresh) throw Error(port.key + ': ' + state.reasons.join(', '))
  const artifact = artifactOf(state.receipt)
  const receipt = engine => {
    const path = resolve(paths.checks, port.key + '--' + engine + '.json')
    return existsSync(path) ? readJson(path) : null
  }
  const gate = { artifact, binding, harness: checkHarness, environmentMajor: majorVersion(version) }
  const check = receipt(environment)
  const problem = checkReceiptProblem(check, gate) ?? guardProblem(receipt('node'), gate)
  if (problem) throw Error(port.key + ': ' + problem.reason)
  if (check.environment !== environment || check.library !== port.library || check.port !== port.id ||
      check.summary?.equal !== binding.corpus.cases) throw Error('Incomplete parity receipt for ' + port.key)
  for (const [id, previous] of expected) {
    const digest = check.cases.find(item => item.id === id)?.referenceDigest
    if (!digest || (previous && digest !== previous)) throw Error('Missing or inconsistent reference digest for ' + id)
    expected.set(id, digest)
  }
  return resolve(repositoryRoot, artifact.path)
}

async function measureLibrary(id) {
  const library = registry.libraries[id]
  const environment = options.environment ?? (library.environments.includes('node') ? 'node' : 'chrome')
  const cases = (await loadCases(library, suite, inputCount)).filter(item => !requestedCases || requestedCases.includes(item.id))
  if (!cases.length) return
  const { identity, binding } = await currentBinding(library)
  if (identity.errors.length) throw Error(identity.errors.join(', '))
  const npm = library.referencePath
  const restricted = resolve(harnessRoot, library.bench.restricted)
  const graph = await moduleGraph(restricted)
  if (graph.errors.length) throw Error(graph.errors.join(', '))
  const arms = { js: npm, 'js-again': npm, 'js-min': await bundledControl(npm), restricted }
  const selected = ports.filter(port => port.library === id)
  const spec = controls[id]
  let match
  if (options.matched && spec && selected.some(port => port.id === spec.port)) {
    // Compare each edit with its parent under identical packaging options.
    arms['restricted-min'] = await bundledControl(restricted)
    arms[spec.name] = await matchedBundle(library)
    match = { name: spec.name, port: spec.port, parent: 'restricted-min' }
  }
  let server, session
  let load = 0
  const runner = resolve(harnessRoot, 'tools/lib/stress-cell.mjs')
  try {
    if (environment !== 'node') {
      const served = [...identity.modules, ...graph.modules].map(m => resolve(repositoryRoot, m.path))
      server = await startServer([...served, ...Object.values(arms), runner, resolve(harnessRoot, 'tools/lib/canonical.mjs'),
        ...selected.map(port => resolve(port.dir, 'dist/index.min.js'))])
      session = await openBrowser(environment, { server, scriptTimeoutMs: 2 * budgetMs })
      if (session.error) throw Error(session.error)
    }
    const engine = session?.environment ?? { name: 'node', version: process.version }
    const expected = new Map(suite === 'corpus' ? cases.map(item => [item.id, null]) : [])
    for (const port of selected) arms[port.id] = requireParity(port, binding, environment, engine, expected)
    const artifacts = Object.fromEntries(Object.entries(arms).map(([key, path]) => [key, fileRecord(path)]))
    const record = {
      engine, npm: library.npm, binding: binding.digest, artifacts, match, cases: {},
      restrictedModules: graph.modules, workloads: fileRecord(suite === 'corpus' ? library.corpusPath : stressPath(id)),
    }
    report.libraries[id] = record
    for (const item of cases) {
      const config = { names: Object.keys(arms), rounds, seed: cellSeed(1, id, item.id), match, digest: expected.get(item.id) }
      const row = await measureStress(item, config, async (name, cycles) => {
        const request = { inputs: item.inputs, form: library.output.form, budgetMs, cycles }
        if (!server) {
          const moduleUrl = pathToFileURL(arms[name]).href
          return runNodeCell(resolve(harnessRoot, 'tools/stress-worker.mjs'), { ...request, moduleUrl },
            { cwd: harnessRoot, callTimeoutMs: budgetMs })
        }
        const query = '?load=' + ++load
        const moduleUrl = server.url(arms[name], query)
        const { result, sessionLost } = await runWatched(session, server, load, server.url(runner, query),
          'runStress', { ...request, moduleUrl }, { callTimeoutMs: budgetMs })
        if (sessionLost) throw Error(result.error.message)
        if (result.cspViolations?.length) throw Error('CSP violation: ' + result.cspViolations.join(', '))
        return result
      })
      const sources = [...Object.values(artifacts), ...graph.modules, ...identity.modules, ...identity.benchVariantModules, record.workloads]
      for (const source of sources) {
        if (source.sha256 !== fileRecord(resolve(repositoryRoot, source.path)).sha256) {
          throw Error('Artifact changed during timing: ' + source.path)
        }
      }
      record.cases[item.id] = row
      console.log(id, item.id, environment, row.error ?? (row.noisy ? 'noisy duplicate npm' : ''))
      for (const [name, arm] of Object.entries(row.arms)) {
        if (arm.status !== 'ok') process.exitCode = 1
        const ratios = arm.ratio == null ? {} : { npm: arm.ratio, restricted: arm.restrictedRatio, ...arm.matchedRatios }
        console.log(name, arm.status, arm.error ?? '', ratios)
      }
      writeJson(out, report)
    }
  } finally {
    try { await session?.driver?.quit() } finally { await server?.close() }
  }
}

for (const id of libraries) await measureLibrary(id)
if (!Object.keys(report.libraries).length) fail('no matching cases')
for (const id of requestedCases ?? []) {
  if (!Object.values(report.libraries).some(lib => Object.hasOwn(lib.cases, id))) fail('unknown case ' + id)
}
if (options.matched && !Object.values(report.libraries).some(lib => lib.match)) fail('no matching control for these ports')
report.finishedAt = new Date().toISOString()
report.endLoad = loadavg()
writeJson(out, report)
console.log(repoPath(out))
