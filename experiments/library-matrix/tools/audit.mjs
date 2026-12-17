#!/usr/bin/env node
// The corpus includes browser-only tasks. A Node invocation for one of those
// tasks cannot substitute for its declared browser environment.
import { verifyToolchains } from './lib/toolchains.mjs'
import { readFileSync, existsSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { resolve } from 'node:path'
import { compositeFreshness } from './lib/composite.mjs'
import {
  artifactOf, checkReceiptProblem, currentBinding, guardProblem, harnessIdentity, harnessRoot, loadRegistry,
  majorVersion, readJson, receiptPaths, receiptsRoot, repoPath, sha256, writeJson,
} from './lib/registry.mjs'

const registry = loadRegistry()
const paths = receiptPaths(receiptsRoot({}))
const check = harnessIdentity('check')
const variantChecks = new Set(['pilot', 'minisearch', 'fflate', 'marked', 'earcut'])
const output = resolve(paths.root, 'audit.json')
const report = { started: new Date().toISOString(), node: process.version, passed: false, ports: [] }
writeJson(output, report)
const states = new Map(registry.ports.map(port => [port.key, compositeFreshness(registry, paths, port)]))
verifyToolchains(states.values())
for (const library of Object.values(registry.libraries)) {
  const { binding, corpus, identity } = await currentBinding(library)
  if (identity.errors.length) throw Error(library.id + ': ' + identity.errors.join('; '))
  for (const port of registry.ports.filter(p => p.library === library.id)) {
    const state = states.get(port.key)
    if (!state.fresh) throw Error(port.key + ': ' + state.reasons.join(', '))
    const artifact = artifactOf(state.receipt)
    const row = { port: port.key, sha256: artifact.sha256, checks: [] }
    for (const env of ['node', 'chrome']) {
      // Also exercise async host APIs in Chrome, even where Node provides a substitute.
      if (env === 'chrome' && library.environments.includes('node') && !library.output.async) continue
      const path = resolve(paths.checks, port.key + '--' + env + '.json')
      const cell = existsSync(path) ? readJson(path) : null
      const guardOnly = !library.environments.includes(env)
      const problem = checkReceiptProblem(cell, {
        artifact, binding, harness: check, requirePass: !guardOnly,
        environmentMajor: env === 'node' ? majorVersion({ version: process.version }) : null,
      })
      if (problem) throw Error(port.key + '/' + env + ': ' + problem.reason)
      if (env === 'node') {
        const guard = guardProblem(cell, { artifact, binding, harness: check })
        if (guard) throw Error(port.key + ': ' + guard.reason)
      }
      if (guardOnly && cell.status !== 'guard-only') throw Error(port.key + ': missing Node runtime guard')
      if (cell.environment !== env || cell.library !== port.library || cell.port !== port.id ||
          cell.summary.equal !== corpus.cases.length || cell.summary.cases !== corpus.cases.length ||
          cell.cases.length !== corpus.cases.length || cell.cases.some((item, i) =>
            item.id !== corpus.cases[i].id || item.status !== 'equal' || item.referenceDigest !== item.portDigest ||
            (!guardOnly && library.bench?.cases.includes(item.id) && !item.referenceDigest))) {
        throw Error('Incorrect receipt coverage for ' + port.key)
      }
      row.checks.push({ path: repoPath(path), sha256: sha256(readFileSync(path)), status: cell.status, cases: guardOnly ? 0 : cell.summary.equal })
    }
    if (library.bench) {
      const generic = variantChecks.has(port.library)
      const verifier = generic ? resolve(harnessRoot, 'tools/check-variants.mjs')
        : resolve(harnessRoot, 'libraries', port.library, 'verify.mjs')
      const args = generic ? [port.library, port.id]
        : library.environments.includes('node') ? [port.language] : ['chrome', port.language]
      const log = execFileSync(process.execPath, [verifier, ...args], { cwd: harnessRoot, encoding: 'utf8', timeout: 300000 })
      row.supplemental = { verifier: repoPath(verifier), sha256: sha256(readFileSync(verifier)), log: log.trim() }
    }
    if (sha256(readFileSync(resolve(port.dir, 'dist/index.min.js'))) !== artifact.sha256) throw Error('Changed during audit: ' + port.key)
    report.ports.push(row)
  }
  console.log(library.id, 'verified')
}
for (const port of registry.ports) {
  const current = compositeFreshness(registry, paths, port)
  const before = states.get(port.key)
  if (!current.fresh || current.receipt.finishedAt !== before.receipt.finishedAt) throw Error('Build changed during audit: ' + port.key)
}
report.passed = true
writeJson(output, report)
console.log(report.ports.length, 'port checks and', report.ports.filter(p => p.supplemental).length, 'supplemental suites passed')
