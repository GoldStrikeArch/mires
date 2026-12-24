#!/usr/bin/env node
// Verify the transitive source lock both before and after a composite measurement.
import { spawnSync } from 'node:child_process'
import { resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { compositeFreshness, hasComponents } from './lib/composite.mjs'
import { harnessRoot, loadRegistry, receiptPaths, receiptsRoot, selectPorts } from './lib/registry.mjs'
import { suiteOptions } from './lib/suites.mjs'

const [command, ...args] = process.argv.slice(2)
if (!['check', 'bench', 'chrome:check', 'node:bench'].includes(command))
  throw new Error('usage: node tools/qualify.mjs <check|bench|chrome:check|node:bench> [worker options]')
const mode = command.split(':').at(-1)
const options = Object.fromEntries(
  ['library', 'language', 'environments', 'matrix', 'receipts'].map((name) => [name, { type: 'string' }])
)
const { values } = parseArgs({ args, options, strict: false, allowPositionals: true })
const registry = loadRegistry(values.matrix)
if (command !== mode) {
  if (values.library !== undefined || values.environments !== undefined)
    throw new Error(command + ' selects its own libraries and environment')
  const suite = suiteOptions(command, registry)
  if (!suite.library) throw new Error('No eligible libraries for ' + command)
  values.library = suite.library
  args.push('--library', suite.library, '--environments', suite.environments)
}
const paths = receiptPaths(receiptsRoot(values))
const selected = selectPorts(registry, { library: values.library, language: values.language }, (message) => {
  throw new Error(message)
})
const applications = selected.filter(hasComponents)
function verify() {
  for (const app of applications) {
    const state = compositeFreshness(registry, paths, app)
    if (state.status === 'stale') throw new Error(app.key + ': ' + state.reasons.join('; '))
  }
}
verify()
const result = spawnSync(process.execPath, [resolve(harnessRoot, 'tools', mode + '.mjs'), ...args], {
  stdio: 'inherit'
})
if (result.error) throw result.error
verify()
process.exitCode = result.status ?? 1
