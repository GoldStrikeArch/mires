#!/usr/bin/env node
// The corpus includes browser-only tasks. A Node invocation for one of those
// tasks cannot substitute for its declared browser environment.
import { readFileSync, existsSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { resolve } from 'node:path'
import { compositeFreshness } from './lib/composite.mjs'
import {
  artifactOf, checkReceiptProblem, currentBinding, harnessIdentity, harnessRoot, loadRegistry,
  majorVersion, readJson, receiptPaths, receiptsRoot, repoPath, sha256, writeJson,
} from './lib/registry.mjs'

const registry = loadRegistry()
const paths = receiptPaths(receiptsRoot({}))
const check = harnessIdentity('check')
const supplemental = new Set(['big-js', 'd3-hierarchy', 'diff', 'jmespath', 'long', 'lz-string', 'noble-hashes'])
const output = resolve(paths.root, 'audit.json')
const report = { started: new Date().toISOString(), node: process.version, passed: false, ports: [] }
writeJson(output, report)
for (const library of Object.values(registry.libraries)) {
  const { binding, corpus } = await currentBinding(library)
  for (const port of registry.ports.filter(p => p.library === library.id)) {
    const state = compositeFreshness(registry, paths, port)
    if (!state.fresh) throw Error(port.key + ': ' + state.reasons.join(', '))
    const artifact = artifactOf(state.receipt)
    const row = { port: port.key, sha256: artifact.sha256, checks: [] }
    for (const env of ['node', 'chrome']) {
      // Require Node checks on all ports, plus real Chrome for browser-only libraries.
      if (env === 'chrome' && library.environments.includes('node') && library.id !== 'ky') continue
      const path = resolve(paths.checks, port.key + '--' + env + '.json')
      const cell = existsSync(path) ? readJson(path) : null
      const problem = checkReceiptProblem(cell, {
        artifact, binding, harness: check,
        environmentMajor: env === 'node' ? majorVersion({ version: process.version }) : null,
      })
      if (problem) throw Error(port.key + '/' + env + ': ' + problem.reason)
      if (cell.environment !== env || cell.library !== port.library || cell.port !== port.id ||
          cell.summary.equal !== corpus.cases.length || cell.summary.cases !== corpus.cases.length) {
        throw Error('Incorrect receipt coverage for ' + port.key)
      }
      row.checks.push({ path: repoPath(path), sha256: sha256(readFileSync(path)), cases: cell.summary.equal })
    }
    if (supplemental.has(port.library)) {
      const verifier = resolve(harnessRoot, 'libraries', port.library, 'verify.mjs')
      const log = execFileSync(process.execPath, [verifier, port.language], { cwd: harnessRoot, encoding: 'utf8', timeout: 300000 })
      row.supplemental = { verifier: repoPath(verifier), sha256: sha256(readFileSync(verifier)), log: log.trim() }
    }
    if (sha256(readFileSync(resolve(port.dir, 'dist/index.min.js'))) !== artifact.sha256) throw Error('Changed during audit: ' + port.key)
    report.ports.push(row)
  }
  console.log(library.id, 'verified')
}
report.passed = true
writeJson(output, report)
console.log(report.ports.length, 'port checks and', report.ports.filter(p => p.supplemental).length, 'supplemental suites passed')
