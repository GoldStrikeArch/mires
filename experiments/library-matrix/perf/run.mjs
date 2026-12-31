import { execFileSync } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { cpus, loadavg } from 'node:os'
import { resolve } from 'node:path'
import { repositoryRoot, writeJson } from '../tools/lib/registry.mjs'
import { cellSeed } from '../tools/lib/protocol.mjs'
import { revision } from '../stress/data.mjs'
import { confirm } from './policy.mjs'
import { hash, prepare } from './workloads.mjs'

const [baseline, mode, list, ...rest] = process.argv.slice(2)
const allowPortDiff = rest.includes('--allow-port-diff') || process.env.MIRES_PERF_ALLOW_PORT_DIFF === '1'
const work = resolve(repositoryRoot, 'build/runtime-perf')
const root = resolve(work, 'runs', new Date().toISOString().replaceAll(':', '-'))
mkdirSync(root, { recursive: true })
const revisionOf = (...args) => execFileSync('git', args, { encoding: 'utf8', cwd: repositoryRoot }).trim()
const report = {
  baseline, mode, comparisonKind: allowPortDiff ? 'end-to-end-port-diff' : 'compiler-only',
  head: revisionOf('rev-parse', 'HEAD'), dirty: Boolean(revisionOf('status', '--porcelain')),
  zed: mode === '--full' ? revision : null, node: process.version, v8: process.versions.v8,
  cpu: cpus()[0].model, started: new Date().toISOString(), status: 'incomplete', cases: [],
}

function publish() {
  writeJson(resolve(root, 'summary.json'), report)
  const lines = [
    '## Mires runtime performance', '',
    '**' + report.status + '** · ' + mode.slice(2) + ' · ' + report.comparisonKind + ' · Node ' + report.node + ' · ' + report.cpu,
    '', 'Baseline `' + baseline + '` · candidate `' + report.head + '`' + (report.dirty ? ' with local changes' : ''),
    '', 'Confirmed slowdowns require two qualifying attempts above 15%. Inconclusive means the duplicate controls could not establish a result.',
    '', 'Lower is faster. Each row shows the last attempt. The artifact contains all attempts and raw timings.',
    '', '| Workload | Verdict | Attempts | Current / baseline | Current / npm | Current / bundled | Current A/A | Baseline A/A |',
    '|---|---|---:|---:|---:|---:|---:|---:|',
  ]
  const fmt = x => x == null ? '—' : x.toFixed(3)
  for (const c of report.cases) {
    const last = c.attempts.at(-1)
    lines.push('| ' + [c.name, c.status, c.attempts.length, ...[last.ratio, last.js?.npm, last.js?.bundled, ...last.aa].map(fmt)].join(' | ') + ' |')
  }
  if (report.active) lines.push('', 'Pending workload `' + report.active + '`')
  writeFileSync(resolve(root, 'summary.md'), lines.join('\n') + '\n')
}

console.log('Performance receipts', root)
publish()
const { cases, compiler, sourceParity } = await prepare(resolve(work, baseline), list.split(','), mode === '--full', { allowPortDiff })
report.compiler = compiler
report.sourceParity = sourceParity
report.comparisonKind = sourceParity.comparisonKind
report.planned = cases.length
const names = new Set()
const fingerprints = new Map()
for (const spec of cases) {
  const name = spec.id + '/' + spec.name
  if (names.has(name)) throw Error('Duplicate case ' + name)
  names.add(name)
  for (const file of Object.values(spec.files)) fingerprints.set(file, hash(file))
}
if (!names.size) throw Error('No performance cases selected')
report.files = Object.fromEntries(fingerprints)
async function runCase(spec, name, attemptOffset = 0, options = { maxAttempts: 5, retryDelayMs: 2000 }) {
  return confirm(async attempt => {
    const idx = attemptOffset + attempt
    const seed = cellSeed(17 + idx, name)
    const load = loadavg()
    const { times, record } = await spec.measure(spec, seed, idx)
    for (const file of Object.values(spec.files)) {
      if (hash(file) !== fingerprints.get(file)) throw Error('Changed during timing: ' + file)
    }
    writeJson(resolve(root, name + '-' + (idx + 1) + '.json'), { load, files: spec.files, record })
    return times
  }, options)
}

const deferred = []
for (const spec of cases) {
  const name = spec.id + '/' + spec.name
  report.active = name
  publish()
  const result = await runCase(spec, name)
  delete report.active
  const entry = { name, ...result }
  report.cases.push(entry)
  console.log(name, result.status, result.attempts.map(a => a.ratio?.toFixed(3) ?? 'noisy').join(', '))
  if (result.status === 'inconclusive' && result.attempts.every(a => a.status === 'noisy')) {
    deferred.push({ spec, entry })
  }
  publish()
}
// Re-run purely A/A-noisy cases once at the end of the suite so any transient shared-runner
// neighbor burst has time to pass without loosening regression or A/A thresholds.
for (const { spec, entry } of deferred) {
  report.active = entry.name
  publish()
  const retry = await runCase(spec, entry.name, entry.attempts.length, { maxAttempts: 2, retryDelayMs: 3000 })
  delete report.active
  entry.attempts.push(...retry.attempts)
  entry.status = retry.status
  console.log(entry.name + ' (deferred)', entry.status, retry.attempts.map(a => a.ratio?.toFixed(3) ?? 'noisy').join(', '))
  publish()
}
report.finished = new Date().toISOString()
report.status = report.cases.some(c => c.status === 'regression') ? 'regression'
  : report.cases.some(c => c.status === 'inconclusive') ? 'inconclusive' : 'pass'
publish()
if (report.status !== 'pass') process.exitCode = 1
