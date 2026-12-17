import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { output, source } from './build.mjs'
import { revision, tasks } from './data.mjs'
import { summarize } from './measurements.mjs'
import { artifactOf, currentBinding, loadRegistry, readJson, receiptPaths, receiptsRoot, sha256 } from '../tools/lib/registry.mjs'
import { compositeFreshness } from '../tools/lib/composite.mjs'

const dir = resolve(output, 'runs')
const run = resolve(dir, process.argv[2] ?? readdirSync(dir).sort().at(-1))
const registry = loadRegistry()
const receipts = receiptPaths(receiptsRoot({}))
const rows = []
const hash = path => sha256(readFileSync(path))
for (const name of Object.keys(tasks)) {
  if (!readdirSync(run).includes(name + '.json')) continue
  const r = readJson(resolve(run, name + '.json'))
  try {
    if (r.status !== 'verified') throw Error(r.error ?? r.status)
    if (r.name !== name || r.revision !== revision || r.id !== tasks[name][0]) throw Error('Invalid workload')
    for (const [file, digest] of Object.entries(r.inputs)) {
      if (hash(resolve(source, file)) !== digest) throw Error('Changed source ' + file)
    }
    const port = registry.ports.find(p => p.library === r.id && p.language === 'rust')
    const state = compositeFreshness(registry, receipts, port)
    if (!state.fresh || artifactOf(state.receipt)?.sha256 !== r.build.portHash ||
        r.build.binding !== (await currentBinding(registry.libraries[r.id])).binding.digest) throw Error('Stale library')
    for (const [key, digest] of Object.entries(r.build.hashes)) {
      if (hash(r.build.files[key]) !== digest) throw Error('Stale ' + key)
    }
    rows.push({ ...summarize(r), node: r.node, cpu: r.cpu, version: r.build.version, load: r.load[0] })
  } catch (error) {
    rows.push({ name, status: 'rejected', error: error.message })
    process.exitCode = 1
  }
}
if (!rows.length) throw Error('No measurements')
const fmt = value => value == null ? '—' : value.toFixed(2)
const lines = [
  '# Large library workloads', '',
  `[Zed revision](https://github.com/GoldStrikeArch/zed/tree/${revision}) · ${rows.length} of ${Object.keys(tasks).length} tasks · ${rows[0].node ?? ''} · ${rows[0].cpu ?? ''}`,
  '',
  'The table compares published packages. See the diff diagnostic below before interpreting gains on jsdiff.',
  '',
  'Elapsed times are medians in milliseconds. Ratios use the median of paired elapsed times, so they can differ from a ratio of medians. Below one favors Mires. JS includes the installed package and a separately bundled, minified build.',
  '',
  'Each search measures eight queries on a retained index, including complete hits. Index construction is timed separately. Filter tasks run 24 queries. Sort runs three. Only the block and scattered edits are synthetic. The real snapshots are replayed in fresh calls with warm code.',
  '',
  '| Case | Samples | npm | Bundled | Mires | Repeat | A/A | vs npm | vs bundled | Stock comparison |',
  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|',
]
for (const r of rows) {
  const m = r.median ?? {}
  lines.push('| ' + [`[${r.name}](${r.name}.json)`, r.samples ?? '—', ...[m.npm, m.js, m.rust, m.repeat, r.aa,
    r.paired?.['rust/npm'].median, r.paired?.['rust/js'].median].map(fmt), r.status].join(' | ') + ' |')
}
lines.push('', 'The middle half of the paired ratios must stay below 0.90 or above 1.10 for both Mires processes against both JS controls to name a direction. Mixed includes noisy or small differences. A duplicate Mires median outside 0.85–1.18 of its peer, or fewer than 16 samples, suppresses speed ratios. This is a screening rule, not a confidence interval.', '',
  '## Workload details', '')
for (const r of rows) {
  if (r.error) lines.push(`- **${r.name}** rejected — ${r.error}`)
  else {
    const s = r.scope
    const detail = s.from ? `${s.path}, ${s.lines} lines, +${s.added}/−${s.removed} from [${s.from.slice(0, 9)}](https://github.com/GoldStrikeArch/zed/tree/${s.from})`
      : s.layout ? `${s.lines} lines, ${s.changed} replacements`
      : s.mode ? `${s.count} documents, ${r.terms} terms` + (r.hits ? `, ${r.hits.reduce((a,b) => a + b)} hits` : '')
      : s.count ? `${s.count} commits, ${s.queries} queries`
      : s.files ? `${s.files} files` : `${s.path}, ${s.bytes} bytes`
    lines.push(`- **${r.name}** uses ${detail}.`)
  }
}
const replay = resolve(run, 'isolated-offset.json')
if (existsSync(replay)) {
  lines.push('', '## Diff sensitivity to array indexing', '',
    'The stock jsdiff frontier uses negative array keys. An experimental copy preallocates an array with nonnegative indices. Its tokenization, linked components and search rules are unchanged. All arms run in isolated processes to avoid cross-arm GC interference.',
    '',
    'Each ratio below divides median Mires time by median modified JS time within one isolated run.',
    '',
    '| Case | Offset JS (ms) | Mires (ms) | Mires / Offset JS | Isolated A/A |',
    '|---|---:|---:|---:|---:|')
  const isolated = readJson(replay)
  for (const extra of isolated.rows) {
    const row = readJson(resolve(run, extra.name + '.json'))
    if (!rows.find(r => r.name === extra.name)?.paired ||
        extra.rounds.some(r => r.arms.npm.outputHash !== row.rounds[0].arms.npm.outputHash ||
          r.arms.npm.inputHash !== row.rounds[0].arms.npm.inputHash)) throw Error('Inconsistent diagnostic inputs')
    const summary = summarize({ ...row, rounds: extra.rounds })
    const ratio = summary.paired ? summary.median.rust / summary.median.js : null
    lines.push(`| ${extra.name} | ${fmt(summary.median?.js)} | ${fmt(summary.median?.rust)} | ${fmt(ratio)} | ${fmt(summary.aa)} |`)
  }
  lines.push('', '[Isolated records](isolated-offset.json)')
}
lines.push('')
writeFileSync(resolve(run, 'summary.json'), JSON.stringify(rows, null, 2) + '\n')
writeFileSync(resolve(run, 'REPORT.md'), lines.join('\n'))
console.log(lines.join('\n'))
