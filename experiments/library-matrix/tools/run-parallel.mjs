#!/usr/bin/env node
// A throughput pass over an already built and checked comparison. Keep one
// owner per engine and workload so all its ports share one verification plan.
import assert from 'node:assert/strict'
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, openSync, closeSync } from 'node:fs'
import { resolve } from 'node:path'
import { harnessIdentity, harnessRoot, loadRegistry, readJson, receiptsRoot, writeJson } from './lib/registry.mjs'

const root = resolve(process.argv[2] ?? resolve(receiptsRoot({}), 'concurrent'))
const matrix = resolve(root, 'matrix.json')
const registry = loadRegistry(matrix)
const all = Object.keys(registry.libraries)
const compute = all.filter(id => registry.libraries[id].environments.includes('node'))
const jobs = [
  ['safari', all],
  ['node', compute],
  ['chrome', ['rbush', 'immutable', 'tanstack-table', 'js-framework', 'react-flow']],
  ['chrome', ['alien-signals', 'd3-force', 'yjs', 'dagre', 'tanstack-virtual']],
  ['firefox', ['tanstack-table', 'rbush']],
  ['firefox', ['alien-signals', 'd3-force', 'js-framework', 'react-flow']],
  ['firefox', ['immutable', 'yjs', 'dagre', 'tanstack-virtual']],
]
for (const engine of ['chrome', 'firefox', 'safari']) {
  assert.deepEqual(jobs.filter(([e]) => e === engine).flatMap(([, ids]) => ids).sort(), [...all].sort())
}
const plan = {
  workers: jobs.length, outsideCpuLimit: 300, warmups: 2, samples: 4, restrictedSamples: 6, jobs,
  harness: harnessIdentity('bench').sha256,
}
const path = resolve(root, 'parallel-schedule.json')
if (existsSync(path)) assert.deepEqual(readJson(path), plan, 'Use a fresh directory for different timing settings')
else {
  for (const [engine, ids] of jobs) {
    for (const p of registry.ports.filter(p => ids.includes(p.library))) {
      for (const id of registry.libraries[p.library].bench.cases) {
        const file = resolve(root, 'bench', p.library, [p.key, engine, id, 'triplet'].join('--') + '.json')
        if (existsSync(file)) throw Error('Cannot replace an existing series at ' + file)
      }
    }
  }
  writeJson(path, plan)
}
const environment = { ...process.env, MIRES_MATRIX_WORKERS: String(jobs.length), MIRES_MATRIX_PARENT: String(process.pid) }
delete environment.CARGO_INCREMENTAL
function report() {
  const result = spawnSync(process.execPath, ['tools/comparison-report.mjs', root], { cwd: harnessRoot, stdio: 'inherit' })
  if (result.status !== 0) throw result.error ?? Error('Could not refresh comparison report')
}
function start([engine, ids], index) {
  const log = openSync(resolve(root, engine + '-' + index + '.log'), 'a')
  const args = ['tools/bench.mjs', '--matrix', matrix, '--receipts', root, '--library', ids.join(','),
    '--environments', engine, '--controlled', '--resume', '--samples', String(plan.samples),
    '--warmups', String(plan.warmups), '--call-timeout', '120']
  const child = spawn(process.execPath, args, { cwd: harnessRoot, env: environment, stdio: ['ignore', log, log] })
  closeSync(log)
  console.log(new Date().toISOString(), 'Started', index, engine, child.pid, ids.join(','))
  return new Promise(resolve => {
    child.on('error', error => { console.error(error); resolve(false) })
    child.on('close', (status, signal) => {
      console.log(new Date().toISOString(), 'Finished', index, engine, status, signal)
      resolve(status === 0)
    })
  })
}
report()
const workers = jobs.map(start)
const timer = setInterval(report, 300_000)
const results = await Promise.all(workers)
clearInterval(timer)
report()
process.exitCode = results.every(Boolean) ? 0 : 1
