// node tools/map-evidence.mjs [controlled-receipts-directory]
// Diagnostic runs only. Probe in-memory copies of both bundles, leaving dist untouched.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { relative, resolve } from 'node:path'
import { fields, instrument, instrumentCollisions, verifyMaps } from './lib/map-probe.mjs'
import { browserIdentity, createDriver } from '../../fingerprintjs-rust-compact/tests/webdriver.mjs'
import {
  artifactOf, freshness, loadRegistry, readJson, receiptPaths, repositoryRoot,
  sha256, walkFiles, writeJson,
} from './lib/registry.mjs'

const root = resolve(process.argv[2] ?? resolve(repositoryRoot, 'build/library-matrix/controlled'))
const registry = loadRegistry(resolve(root, 'matrix.json'))

// Compare Rust files in full. The port manifests document the different imports.
function compareSources(base, host) {
  const files = dir => walkFiles(dir).map(path => relative(dir, path))
  const paths = files(base)
  assert.deepEqual(files(host), paths)
  const changed = []
  for (const path of paths) {
    const source = readFileSync(resolve(base, path), 'utf8')
    const next = source.replaceAll('use std::collections::HashMap;', 'use mires::collections::HashMap;')
    assert.equal(readFileSync(resolve(host, path), 'utf8'), next, path)
    if (source !== next) changed.push(path)
  }
  assert.ok(changed.length)
  return changed
}

// Run one case in a fresh headless page. Blob URLs keep both copies inside this page.
async function execute(driver, source, code, input) {
  await driver.get('about:blank')
  const response = await driver.executeAsyncScript(function (plain, instrumented, json, done) {
    async function evaluate(text) {
      const url = URL.createObjectURL(new Blob([text], { type: 'text/javascript' }))
      try {
        const module = await import(url)
        const output = await module.run(JSON.parse(json))
        return { output, roles: module.__mapEvidence?.roles }
      } finally {
        URL.revokeObjectURL(url)
      }
    }
    evaluate(plain).then(async original => {
      const result = await evaluate(instrumented)
      if (JSON.stringify(original.output) !== JSON.stringify(result.output)) throw Error('Probe changed the result')
      done(JSON.stringify(result))
    }).catch(error => done(JSON.stringify({ error: error.stack || String(error) })))
  }, source, code, JSON.stringify(input))
  const result = JSON.parse(response)
  if (result.error) throw Error(result.error)
  return result
}

async function inspect(driver, id) {
  // Dagre's standard ordered index already lowers to Map. Probe it as a
  // baseline so that a source-level change alone cannot imply a speedup.
  const ids = id === 'dagre' ? ['rust'] : ['rust', 'rust-host']
  const ports = ids.map(arm => registry.ports.find(p => p.library === id && p.id === arm))
  const importsChanged = ports.length === 2 ? compareSources(...ports.map(port => resolve(port.dir, 'src'))) : []
  const { input } = readJson(registry.libraries[id].corpusPath).cases.find(item => item.id === 'bench-small')
  const bundles = []
  let outputDigest
  let build
  for (const port of ports) {
    const { fresh, reasons, receipt } = freshness(registry, receiptPaths(root), port)
    assert.ok(fresh, reasons.join(', '))
    const { toolchain, settings } = readJson(resolve(port.dir, 'dist/meta.json'))
    build ??= { toolchain, settings }
    assert.deepEqual({ toolchain, settings }, build)
    for (const name of ['index.js', 'index.min.js']) {
      const artifact = artifactOf(receipt, name)
      const source = readFileSync(resolve(repositoryRoot, artifact.path), 'utf8')
      assert.equal(sha256(source), artifact.sha256)
      const { code, sites } = instrument(source, fields[id])
      const { output, roles } = await execute(driver, source, code, input)
      const digest = sha256(JSON.stringify(output))
      outputDigest ??= digest
      assert.equal(digest, outputDigest, 'Different output from ' + artifact.path)
      bundles.push({ port: port.id, artifact, sites, roles })
    }
  }
  const storage = verifyMaps(id, bundles)
  console.log(id, storage, 'verified')
  return { importsChanged, build, inputDigest: sha256(JSON.stringify(input)), outputDigest, bundles }
}

// Immutable's only std HashMap is a secondary collision index. Observe both
// monomorphizations of the 16-entry threshold in a disposable Node module.
// A positive control guards against a probe that always reports no activity.
async function collisionIndex() {
  const port = registry.ports.find(p => p.library === 'immutable' && p.id === 'rust')
  const { fresh, reasons, receipt } = freshness(registry, receiptPaths(root), port)
  assert.ok(fresh, reasons.join(', '))
  const artifact = artifactOf(receipt, 'index.min.js')
  const source = readFileSync(resolve(repositoryRoot, artifact.path), 'utf8')
  assert.equal(sha256(source), artifact.sha256)
  const code = instrumentCollisions(source)
  const load = text => import('data:text/javascript;base64,' + Buffer.from(text).toString('base64'))
  const original = await load(source)
  const probed = await load(code)
  const lib = registry.libraries.immutable
  const { variant } = await import('../libraries/immutable/bench-variant.mjs')
  const cases = readJson(lib.corpusPath).cases
  const results = {}
  for (const id of ['collide-large', ...lib.bench.cases]) {
    const { input } = cases.find(item => item.id === id)
    const positive = id === 'collide-large'
    // Include the first and last checks, all warmup and sample variants, and
    // every arm's disjoint challenge. The base input only needs testing once.
    const last = positive ? 0 : 15 * lib.bench.iterations[id] + 4
    const observed = { inputs: last + 1, tests: 0, largest: 0, eligible: 0 }
    for (let k = 0; k <= last; k++) {
      const value = k ? variant(structuredClone(input), k) : input
      assert.deepEqual(probed.run(structuredClone(value)), original.run(structuredClone(value)))
      for (const n of probed.lengths) {
        observed.tests++
        observed.largest = Math.max(n, observed.largest)
        if (n >= 16) observed.eligible++
      }
      probed.lengths.length = 0
    }
    assert.equal(observed.eligible > 0, positive, 'Recheck Immutable map coverage on ' + id)
    results[id] = observed
  }
  return { node: process.version, artifact, threshold: 16, results }
}

const immutable = await collisionIndex()
const driver = await createDriver('chrome', repositoryRoot)
try {
  const report = {
    schema: 2,
    browser: await browserIdentity(driver),
    case: 'bench-small',
    method: 'One untimed Chrome run of the original and one of a probed copy per bundle. All outputs must agree within a library. The separate Immutable check runs in Node on all scheduled inputs and a positive control.',
    immutable,
    sites: 'One-based line and column of each field initializer in the original bundle.',
    objects: 'Distinct backing objects observed at these assignments. A Rust move can copy a record or reuse a Map.',
    accesses: 'Observed Map method calls, T1 control and key buffer accesses or mires-std control buffer accesses after capture. Counts use different units.',
    libraries: {},
  }
  for (const id of Object.keys(fields)) report.libraries[id] = await inspect(driver, id)
  writeJson(resolve(root, 'map-evidence.json'), report)
} finally {
  await driver.quit()
}
