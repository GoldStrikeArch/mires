import { execFileSync } from 'node:child_process'
import { mkdirSync, writeFileSync } from 'node:fs'
import { cpus, loadavg } from 'node:os'
import { resolve } from 'node:path'
import { repositoryRoot, writeJson } from '../tools/lib/registry.mjs'
import { cellSeed } from '../tools/lib/protocol.mjs'
import { revision } from '../stress/data.mjs'
import { confirm } from './policy.mjs'
import { hash, prepare } from './workloads.mjs'

const [baseline, mode, list] = process.argv.slice(2)
const work = resolve(repositoryRoot, 'build/runtime-perf')
const root = resolve(work, 'runs', new Date().toISOString().replaceAll(':', '-'))
mkdirSync(root, { recursive: true })
const revisionOf = (...args) => execFileSync('git', args, { encoding: 'utf8', cwd: repositoryRoot }).trim()
const report = {
  baseline, mode, head: revisionOf('rev-parse', 'HEAD'), dirty: Boolean(revisionOf('status', '--porcelain')),
  zed: mode === '--full' ? revision : null, node: process.version, v8: process.versions.v8,
  cpu: cpus()[0].model, started: new Date().toISOString(), status: 'incomplete', cases: [],
}

function publish() {
  writeJson(resolve(root, 'summary.json'), report)
  const lines = [
    '## Mires runtime performance', '',
    '**' + report.status + '** · ' + mode.slice(2) + ' · Node ' + report.node + ' · ' + report.cpu,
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
const { cases, compiler } = await prepare(resolve(work, baseline), list.split(','), mode === '--full')
report.compiler = compiler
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
for (const spec of cases) {
  const name = spec.id + '/' + spec.name
  report.active = name
  publish()
  const result = await confirm(async attempt => {
    const seed = cellSeed(17 + attempt, name)
    const load = loadavg()
    const { times, record } = await spec.measure(spec, seed)
    for (const file of Object.values(spec.files)) {
      if (hash(file) !== fingerprints.get(file)) throw Error('Changed during timing: ' + file)
    }
    writeJson(resolve(root, name + '-' + (attempt + 1) + '.json'), { load, files: spec.files, record })
    return times
  })
  delete report.active
  report.cases.push({ name, ...result })
  console.log(name, result.status, result.attempts.map(a => a.ratio?.toFixed(3) ?? 'noisy').join(', '))
  publish()
}
report.finished = new Date().toISOString()
report.status = report.cases.some(c => c.status === 'regression') ? 'regression'
  : report.cases.some(c => c.status === 'inconclusive') ? 'inconclusive' : 'pass'
publish()
if (report.status !== 'pass') process.exitCode = 1
