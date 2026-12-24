#!/usr/bin/env node
// The corpus includes browser-only tasks. A Node invocation for one of those
// tasks cannot substitute for its declared browser environment.
import { verifyToolchains } from './lib/toolchains.mjs'
import { readFileSync, existsSync } from 'node:fs'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { resolve } from 'node:path'
import { compositeFreshness } from './lib/composite.mjs'
import { auditEnvironments, supplementalCheck } from './lib/suites.mjs'
import {
  artifactOf, checkReceiptProblem, currentBinding, guardProblem, harnessIdentity, harnessRoot, loadRegistry,
  integerOption, majorVersion, parseOptions, readJson, receiptPaths, receiptsRoot, repoPath, sha256, usageError, writeJson,
} from './lib/registry.mjs'

const usage = 'usage: node tools/audit.mjs [--jobs N]'
const options = parseOptions(process.argv.slice(2), { tool: 'audit.mjs', usage, known: ['jobs'] })
const jobs = integerOption(options, 'jobs', 1, 1, message => usageError('audit.mjs', usage, message))
const run = promisify(execFile)
const registry = loadRegistry()
const paths = receiptPaths(receiptsRoot({}))
const check = harnessIdentity('check')
const output = resolve(paths.root, 'audit.json')
const report = { started: new Date().toISOString(), node: process.version, passed: false, ports: [] }
writeJson(output, report)
const states = new Map(registry.ports.map(port => [port.key, compositeFreshness(registry, paths, port)]))
verifyToolchains(states.values())
for (const library of Object.values(registry.libraries)) {
  const { binding, corpus, identity } = await currentBinding(library)
  if (identity.errors.length) throw Error(library.id + ': ' + identity.errors.join('; '))
  async function verifyPort(port) {
    const state = states.get(port.key)
    if (!state.fresh) throw Error(port.key + ': ' + state.reasons.join(', '))
    const artifact = artifactOf(state.receipt)
    const row = { port: port.key, sha256: artifact.sha256, checks: [] }
    for (const env of auditEnvironments(library)) {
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
      const { verifier, args } = supplementalCheck(library, port)
      const { stdout } = await run(process.execPath, [verifier, ...args], { cwd: harnessRoot, encoding: 'utf8', timeout: 300000 })
      row.supplemental = { verifier: repoPath(verifier), sha256: sha256(readFileSync(verifier)), log: stdout.trim() }
    }
    if (sha256(readFileSync(resolve(port.dir, 'dist/index.min.js'))) !== artifact.sha256) throw Error('Changed during audit: ' + port.key)
    return row
  }
  // Each verifier gets a separate process. Keep receipt order independent of completion order.
  const ports = registry.ports.filter(p => p.library === library.id)
  for (let i = 0; i < ports.length; i += jobs) {
    const results = await Promise.allSettled(ports.slice(i, i + jobs).map(verifyPort))
    for (const result of results) {
      if (result.status === 'rejected') throw result.reason
      report.ports.push(result.value)
    }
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
