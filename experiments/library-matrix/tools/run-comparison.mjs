#!/usr/bin/env node
// Restartable run of the ten-workload comparison. All generated files,
// including the host-map port sources, live under a separate receipt root.
import { spawnSync } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
import {
  artifactOf, buildReceiptPath, checkReceiptProblem, currentBinding, freshness, guardProblem,
  harnessIdentity, harnessRoot, loadRegistry, majorVersion, readJson, receiptPaths, receiptsRoot,
} from './lib/registry.mjs'
import { verifyToolchains } from './lib/toolchains.mjs'

const positional = process.argv.slice(2).filter(arg => arg !== '--parallel')
if (positional.length > 1 || positional.some(arg => arg.startsWith('-'))) {
  throw Error('Usage: node tools/run-comparison.mjs [directory] [--parallel]')
}
const requestedParallel = process.argv.includes('--parallel')
const root = resolve(positional[0] ?? resolve(receiptsRoot({}), requestedParallel ? 'concurrent' : 'controlled'))
const parallel = requestedParallel || existsSync(resolve(root, 'parallel-schedule.json'))
if (existsSync(resolve(root, 'serial/harness.json'))) throw Error('Archived series. Use a fresh directory for a new run.')
if (root === receiptsRoot({})) throw Error('Choose a separate directory for the comparison')
const matrix = resolve(root, 'matrix.json')
const paths = receiptPaths(root)
const args = ['--matrix', matrix, '--receipts', root]
const environment = { ...process.env }
delete environment.CARGO_INCREMENTAL
function run(tool, options, required = true) {
  const result = spawnSync(process.execPath, ['tools/' + tool + '.mjs', ...options], {
    stdio: 'inherit', cwd: harnessRoot, env: environment,
  })
  if (result.error) throw result.error
  if (result.signal) throw Error(tool + ' interrupted by ' + result.signal)
  if (result.status !== 0 && (required || result.status !== 1)) throw Error(tool + ' exited ' + result.status)
  return result.status
}

run('comparison-matrix', [root])
const registry = loadRegistry(matrix)
const check = harnessIdentity('check')
const earlier = receiptPaths(receiptsRoot({}))
mkdirSync(paths.builds, { recursive: true })
for (const port of registry.ports) {
  const path = buildReceiptPath(paths, port)
  if (!existsSync(path) && freshness(registry, earlier, port).fresh) copyFileSync(buildReceiptPath(earlier, port), path)
  if (freshness(registry, paths, port).fresh) continue
  run('build', [...args, '--clean', '--library', port.library, '--language', port.id])
}
const states = new Map(registry.ports.map(port => [port.key, freshness(registry, paths, port)]))
for (const [id, state] of states) if (!state.fresh) throw Error('Stale build ' + id + ' ' + state.reasons.join(', '))
verifyToolchains(states.values())
run('map-evidence', [root])

// Recheck missing or changed receipts before measurement. Node also runs the
// runtime guard for browser-only targets. Browser version is rechecked by bench.
const bindings = new Map()
for (const library of Object.values(registry.libraries)) {
  const { identity, binding } = await currentBinding(library)
  if (identity.errors.length) throw Error(identity.errors.join(', '))
  bindings.set(library.id, binding)
}
const engines = ['node', 'chrome', 'firefox', 'safari']
const allowed = (id, engine) => registry.libraries[id].environments.includes(engine)
const groups = new Map()
for (const engine of engines) {
  const needed = new Map()
  for (const port of registry.ports) {
    const timed = allowed(port.library, engine)
    if (!timed && engine !== 'node') continue
    const path = resolve(paths.checks, port.key + '--' + engine + '.json')
    const receipt = existsSync(path) && readJson(path)
    const settings = {
      artifact: artifactOf(states.get(port.key).receipt), binding: bindings.get(port.library),
      harness: check, requirePass: timed,
      environmentMajor: engine === 'node' ? majorVersion({ version: process.version }) : null,
    }
    if (receipt && !checkReceiptProblem(receipt, settings) && (engine !== 'node' || !guardProblem(receipt, settings))) continue
    if (!needed.has(port.library)) needed.set(port.library, [])
    needed.get(port.library).push(port.id)
  }
  for (const [lib, ids] of needed) {
    const key = engine + '/' + ids.join(',')
    if (!groups.has(key)) groups.set(key, { engine, languages: ids.join(','), libraries: [] })
    groups.get(key).libraries.push(lib)
  }
}
for (const { engine, languages, libraries } of groups.values()) {
  const code = run('check', [...args, '--library', libraries.join(','), '--language', languages,
    '--environments', engine, '--call-timeout', '120'], false)
  if (code) console.warn('Check failures in ' + engine + ' will be excluded by the timing gate')
}
const report = () => run('comparison-report', [root])
report()
if (parallel) {
  process.exitCode = run('run-parallel', [root], false)
} else {
  for (const engine of engines) {
    const libraries = Object.keys(registry.libraries).filter(id => allowed(id, engine))
    const code = run('bench', [...args, '--library', libraries.join(','), '--environments', engine,
      '--controlled', '--resume', '--samples', '12', '--warmups', '3', '--call-timeout', '120'], false)
    if (code) process.exitCode = 1
    report()
  }
}
