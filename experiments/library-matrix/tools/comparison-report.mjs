#!/usr/bin/env node
// Local, read-only inspection of controlled comparison receipts. Rebuild the
// five Markdown views and the CSV as checks and timings arrive, in any order.
//   node tools/comparison-report.mjs ../../build/library-matrix/controlled

import { existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { relative, resolve } from 'node:path'
import { digestText, inputText } from './lib/canonical.mjs'
import { PROTOCOL_VERSION, mulberry32, summarize, williamsRows } from './lib/protocol.mjs'
import {
  artifactOf, checkReceiptProblem, currentBinding, freshness, guardProblem, harnessIdentity, harnessRoot,
  loadRegistry, majorVersion, receiptPaths, sha256,
} from './lib/registry.mjs'
import { mapComparison } from './lib/map-probe.mjs'
import { verifyToolchains } from './lib/toolchains.mjs'

if (process.argv.length !== 3) throw Error('Usage: node tools/comparison-report.mjs <controlled receipts directory>')
const root = resolve(process.argv[2])
const registry = loadRegistry(resolve(root, 'matrix.json'))
const paths = receiptPaths(root)
const checks = harnessIdentity('check')
const timings = harnessIdentity('bench')
const scheduleFile = resolve(root, 'parallel-schedule.json')
const parallel = existsSync(scheduleFile) ? JSON.parse(readFileSync(scheduleFile, 'utf8')) : null
if (parallel && (parallel.harness !== timings.sha256 || parallel.workers !== 7 || parallel.outsideCpuLimit !== 300 ||
    parallel.samples !== 4 || parallel.restrictedSamples !== 6 || parallel.warmups !== 2)) {
  throw Error('The parallel timing plan does not match the current runner')
}
// Allow read-only inspection of an earlier serial run. Only its archived
// coordinator and CPU accounting can differ from the active timing harness.
function serialIdentity() {
  const archive = resolve(root, 'serial')
  if (!existsSync(resolve(archive, 'harness.json'))) return timings.sha256
  const saved = JSON.parse(readFileSync(resolve(archive, 'harness.json'), 'utf8'))
  const files = timings.files.map(([file, hash]) => [file,
    ['tools/bench.mjs', 'tools/lib/quiet.mjs'].includes(file) ? sha256(readFileSync(resolve(archive, file))) : hash])
  const identity = sha256(JSON.stringify(files))
  if (identity !== saved.sha256 || JSON.stringify(files) !== JSON.stringify(saved.files)) throw Error('Stale serial timing harness')
  return identity
}
const nodeHarness = parallel ? timings.sha256 : serialIdentity()
const engines = { node: 'Node.js', chrome: 'Chrome', firefox: 'Firefox', safari: 'Safari' }
const ports = Object.keys(registry.languages)
const host = 'rust-host'
const label = id => id === host ? 'Rust (mires::collections)' : registry.languages[id].label
const libraries = Object.values(registry.libraries)
const generated = new Date().toISOString()

// Only the registered cells can contribute. An older run summary or another
// design in the same folder can never replace a missing or rejected cell.
const builds = new Map()
for (const port of registry.ports) {
  try {
    builds.set(port.key, freshness(registry, paths, port))
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error
    builds.set(port.key, { fresh: false, status: 'incomplete-build' })
  }
}
for (const language of ports) {
  const states = registry.ports.filter(p => p.language === language).map(p => builds.get(p.key))
  try {
    verifyToolchains(states)
  } catch (error) {
    console.warn(error.message)
    for (const state of states) if (state.fresh) state.status = 'mixed-sdk'
  }
}

function receipt(file) {
  const path = resolve(root, file)
  if (!existsSync(path)) return {}
  const bytes = readFileSync(path)
  try {
    return { file, cell: JSON.parse(bytes), digest: sha256(bytes) }
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error
    return { file } // The writer may still be filling the file.
  }
}

function identifies(cell, port, engine) {
  return cell?.library === port.library && cell.port === port.id &&
    cell.language === port.language && cell.environment === engine
}

function parity({ state, artifact, binding, port, engine, check, guard }) {
  if (state.status !== 'fresh') return state.status
  if (!artifact || state.receipt.port !== port.id || state.receipt.library !== port.library ||
      state.receipt.language !== port.language) return 'stale-build'
  const expected = { artifact, binding, harness: checks }
  const problem = checkReceiptProblem(check.cell, {
    ...expected, environmentMajor: engine === 'node' ? majorVersion({ version: process.version }) : null,
  })
  if (problem) return problem.status
  if (!identifies(check.cell, port, engine) || !check.cell.environmentIdentity?.version ||
      check.cell.node !== process.version || (engine === 'node' && check.cell.environmentIdentity.version !== process.version)) return 'stale-check'
  if (!identifies(guard.cell, port, 'node') || guardProblem(guard.cell, expected)) return 'runtime-guard'
  return 'pass'
}

const referenceFiles = new Map()
function verifiedFile(digest) {
  if (!/^[0-9a-f]{64}$/.test(digest)) return false
  if (!referenceFiles.has(digest)) {
    const file = resolve(root, 'references', digest + '.mjs')
    referenceFiles.set(digest, existsSync(file) && sha256(readFileSync(file)) === digest)
  }
  return referenceFiles.get(digest)
}

const metrics = {
  'port/js': 'port-a/js',
  'port/bundled-js': 'port-a/bundled',
  'port-b/js': 'port-b/js',
  'A/A': 'port-a/port-b',
}
const controls = {
  'port/restricted-js': 'port-a/restricted',
  'restricted-A/A': 'restricted/restricted-b',
  'restricted/bundled-js': 'restricted/bundled',
}
const positive = n => Number.isFinite(n) && n > 0
const close = (a, b) => positive(a) && Math.abs(a / b - 1) < 1e-9

// Check the recorded order independently of the scheduler. A field reporting
// that the number of samples is balanced cannot establish the actual order.
function balanced({ arms, samples, order }) {
  const labels = arms.map(a => a.label)
  const n = labels.length
  if (new Set(labels).size !== n || !Array.isArray(order) || order.length !== samples) return false
  for (let offset = 0; offset < samples; offset += n) {
    const block = order.slice(offset, offset + n)
    if (block.some(row => typeof row !== 'string' || row.length !== n ||
        labels.some(label => !row.includes(label)))) return false
    const pairs = new Set()
    for (let i = 0; i < n; i++) {
      if (new Set(block.map(row => row[i])).size !== n) return false
      if (i) for (const row of block) pairs.add(row.slice(i - 1, i + 1))
    }
    if (pairs.size !== n * (n - 1)) return false
  }
  return true
}

function matched({ arms, pickSeed, planDigest, variantPicks, samples, warmups }, calls) {
  const rounds = samples + warmups
  if (!/^sha256:[0-9a-f]{64}$/.test(planDigest) || !Number.isInteger(pickSeed) ||
      !Array.isArray(variantPicks) || variantPicks.length !== rounds) return false
  const random = mulberry32(pickSeed)
  if (variantPicks.some(pick => pick !== Math.floor(random() * calls))) return false
  // One random and one final output per round (deduplicated), plus the disjoint challenge.
  const expected = rounds + variantPicks.filter(pick => pick !== calls - 1).length + 1
  return arms.every((arm, i) => arm.nextVariant === rounds * calls && arm.verifiedOutputs === expected &&
    arm.challengeVariant === rounds * calls + i + 1)
}

function qualify(context, row, cell) {
  const { port, engine, binding, artifact, check, library, inputs } = context
  if (row.parity !== 'pass') return row.parity
  if (!cell) return row.timing ? 'incomplete' : 'not-run'
  if (!identifies(cell, port, engine) || cell.design !== 'triplet' || cell.case !== row.case ||
      cell.harness?.sha256 !== (engine === 'node' ? nodeHarness : timings.sha256) || cell.benchProtocol !== PROTOCOL_VERSION ||
      cell.binding?.digest !== binding.digest || cell.artifact?.sha256 !== artifact.sha256) return 'stale-timing'
  if (cell.status !== 'ok') return cell.status || 'invalid'
  if (cell.checkReceipt?.sha256 !== check.digest || cell.checkReceipt.status !== 'pass' ||
      cell.node !== check.cell.node || cell.environmentIdentity?.version !== row.version) return 'stale-check'
  const result = cell.result
  if (result?.status !== 'ok' || result.protocol !== PROTOCOL_VERSION ||
      result.port !== port.id || result.library !== library.id || result.case !== row.case ||
      result.design !== 'triplet' || result.cspViolations?.length) return 'invalid-result'
  const expected = check.cell.cases?.find(item => item.id === row.case && item.status === 'equal')?.referenceDigest
  if (!expected || result.checksum !== expected || !result.checksumMatchesExpected || !result.checksumsAgree ||
      !result.deterministic || result.matchedInputs !== true || !result.inputVerified ||
      result.inputSha256 !== inputs[row.case]) return 'unmatched-inputs'
  const control = result.control
  const concurrent = parallel
  if (concurrent ? control?.parallel?.workers !== parallel.workers : control?.parallel) return 'wrong-run-mode'
  if (control?.accepted !== true || result.hidden || control.limit !== (parallel?.outsideCpuLimit ?? 130) ||
      !control.start?.mains || !(control.start.foreign <= control.limit) ||
      !control.readings?.length || control.readings.some(r => !r.mains || !positive(r.seconds))) return 'control-rejected'
  const outside = control.readings.reduce((total, r) => total + r.foreign * r.seconds, 0) /
    control.readings.reduce((total, r) => total + r.seconds, 0)
  if (!(outside <= control.limit) || Math.abs(outside - control.meanCpu) > 1e-9) return 'control-rejected'
  if (row.retries > 2 || result.previousAttempts?.some(a =>
    !['disturbed', 'aa-out-of-range'].includes(a.status) || a.planDigest !== result.planDigest)) return 'invalid-retry'
  const calls = library.bench.iterations?.[row.case]
  const restricted = Boolean(library.bench.restricted)
  const arms = result.arms
  if (!Array.isArray(arms) || arms.length !== (restricted ? 6 : 4) || result.samplesBalanced !== true ||
      result.samples % williamsRows(arms.length).length !== 0 || !balanced(result)) return 'unbalanced'
  const samples = concurrent ? (restricted ? parallel.restrictedSamples : parallel.samples) : 12
  if (!Number.isSafeInteger(calls) || calls < 1 || result.samples !== samples || result.warmups !== (concurrent ? parallel.warmups : 3) ||
      arms.some(arm => arm.iterationsPerSample !== calls) || !matched(result, calls)) return 'wrong-schedule'
  const times = {}
  for (const arm of arms) {
    if (!Array.isArray(arm.sampleMs) || arm.sampleMs.length !== result.samples ||
        !arm.sampleMs.every(positive) || arm.finalChecksum !== expected ||
        !close(arm.perCallMs?.p50, summarize(arm.sampleMs).p50 / calls)) return 'invalid-samples'
    times[arm.key] = arm
  }
  if (!verifiedFile(times.bundled?.sha256) || (restricted &&
      (!verifiedFile(times.restricted?.sha256) || times['restricted-b']?.sha256 !== times.restricted.sha256))) return 'stale-control'
  if (times.bundled.sourceSha256 !== binding.reference.adapter || (restricted &&
      (times.restricted.sourceSha256 !== context.restrictedSource ||
       times['restricted-b'].sourceSha256 !== context.restrictedSource))) return 'stale-control'
  const required = restricted ? { ...metrics, ...controls } : metrics
  const values = {}
  if (!Array.isArray(result.comparisons)) return 'missing-ratios'
  for (const [name, pair] of Object.entries(required)) {
    const [a, b] = pair.split('/').map(key => times[key])
    const comparison = result.comparisons.find(item => item.name === name)
    if (!a || !b || comparison?.of !== pair ||
        !close(comparison.p50, a.perCallMs.p50 / b.perCallMs.p50)) return 'invalid-ratios'
    values[name] = comparison.p50
  }
  const a = times['port-a']
  const js = times.js
  const paired = a.sampleMs.map((ms, i) => ms / js.sampleMs[i]).sort((x, y) => x - y)
  const quantile = p => paired[Math.ceil(p * paired.length) - 1]
  if (!Array.isArray(result.aaRange) || result.aaRange.length !== 2) return 'missing-control'
  const [low, high] = result.aaRange
  if (low !== 0.85 || high !== 1.18 ||
      Object.keys(required).some(key => key.endsWith('A/A') && (values[key] < low || values[key] > high))) return 'aa-out-of-range'
  row.values = {
    low, high,
    bundled: 'references/' + times.bundled.sha256 + '.mjs',
    restricted: restricted ? 'references/' + times.restricted.sha256 + '.mjs' : null,
    samples: result.samples, warmups: result.warmups, calls,
    portMs: a.perCallMs.p50, jsMs: js.perCallMs.p50, ...values,
    q1: quantile(0.25), paired: quantile(0.5), q3: quantile(0.75),
    'bundled-js/js': times.bundled.perCallMs.p50 / js.perCallMs.p50,
    'restricted-js/js': restricted ? times.restricted.perCallMs.p50 / js.perCallMs.p50 : null,
  }
  return 'ok'
}

const evidence = receipt('map-evidence.json').cell
const mapProbes = new Map()
const rows = []
for (const library of libraries) {
  const { identity, binding, corpus } = await currentBinding(library)
  if (identity.errors.length) throw Error(library.id + ' ' + identity.errors.join(', '))
  const inputs = {}
  for (const id of library.bench.cases) {
    inputs[id] = await digestText(inputText(corpus.cases.find(item => item.id === id).input))
  }
  const restrictedSource = library.bench.restricted && sha256(readFileSync(resolve(harnessRoot, library.bench.restricted)))
  const targets = registry.ports.filter(p => p.library === library.id)
  if (ports.some(id => !targets.some(p => p.id === id))) throw Error('Incomplete base matrix for ' + library.id)
  if (targets.some(port => port.id === host)) {
    const input = corpus.cases.find(item => item.id === 'bench-small').input
    const comparison = mapComparison(library.id, evidence, sha256(JSON.stringify(input)), (arm, file) => {
      const state = builds.get(library.id + '--' + arm)
      return state?.status === 'fresh' ? artifactOf(state.receipt, file) : null
    })
    mapProbes.set(library.id, comparison)
  }
  for (const port of targets) {
    const state = builds.get(port.key)
    const artifact = artifactOf(state.receipt)
    const guard = receipt('checks/' + port.key + '--node.json')
    for (const engine of library.environments) {
      const check = engine === 'node' ? guard : receipt('checks/' + port.key + '--' + engine + '.json')
      const context = { library, port, engine, state, artifact, binding, inputs, restrictedSource, guard, check }
      const status = parity(context)
      for (const id of library.bench.cases) {
        const timing = receipt('bench/' + library.id + '/' + [port.key, engine, id, 'triplet'].join('--') + '.json')
        const row = {
          engine, version: check.cell?.environmentIdentity?.version, library: library.id, case: id, port: port.id,
          mapStorage: port.id === host ? mapProbes.get(library.id)?.summary ?? 'unverified' : undefined,
          language: label(port.id), parity: status, build: state.receipt && 'builds/' + port.key + '.json',
          check: check.file, guard: guard.file, timing: timing.file, artifact: artifact?.sha256,
          equalCases: status === 'pass' ? check.cell.summary.equal : 0,
          measuredAt: timing.cell?.measuredAt,
          retries: timing.cell?.result && (timing.cell.result.previousAttempts?.length ?? 0),
          outsideCpu: timing.cell?.result?.control?.meanCpu,
          workers: timing.cell?.result?.control && (timing.cell.result.control.parallel?.workers ?? 1),
          mode: timing.cell && (engine === 'node' ? 'fresh process' : (timing.cell.environmentIdentity?.headless ? 'headless' : 'headed')),
        }
        row.status = qualify(context, row, timing.cell)
        rows.push(row)
      }
    }
  }
}

const ok = row => row.status === 'ok'
const unique = items => [...new Set(items)]
const link = (title, path) => path ? '[' + title + '](' + path + ')' : ''
const fmt = value => positive(value) ? value.toFixed(3) : '—'
const count = list => list.filter(ok).length + '/' + list.length
const geomean = values => values.length ? Math.exp(values.reduce((sum, n) => sum + Math.log(n), 0) / values.length) : null
const table = (header, body) => [header, header.map(() => '---'), ...body]
  .map(row => '| ' + row.join(' | ') + ' |').join('\n')

function save(file, content) {
  const target = resolve(root, file)
  const temp = target + '.' + process.pid + '.tmp'
  writeFileSync(temp, content + '\n')
  renameSync(temp, target)
}

function summarizeEngine(engine) {
  const all = rows.filter(row => row.engine === engine)
  const versions = unique(all.filter(ok).map(row => row.version))
  if (versions.length > 1) {
    for (const row of all.filter(ok)) {
      row.status = 'mixed-engine'
      delete row.values
    }
  }
  const base = all.filter(row => row.port !== host)
  const variants = all.filter(row => row.port === host)
  const groups = libraries.filter(lib => lib.environments.includes(engine)).map(lib => {
    const cells = all.filter(row => row.library === lib.id)
    const standard = cells.filter(row => row.port !== host)
    const common = lib.bench.cases.filter(id => ports.every(p =>
      standard.some(row => row.port === p && row.case === id && ok(row))))
    for (const row of standard) row.common = common.includes(row.case)
    for (const row of cells.filter(r => r.port === host && ok(r))) {
      const rust = standard.find(r => r.port === 'rust' && r.case === row.case && ok(r))
      if (rust && mapProbes.get(lib.id)?.changed) {
        row.values.hostVsRust = row.values.portMs / rust.values.portMs
        row.values.hostVsRustNormalized = row.values['port/js'] / rust.values['port/js']
      }
    }
    function mean(key, port) {
      return geomean(standard.filter(row => row.common && (!port || row.port === port)).map(row => row.values[key]))
    }
    return { lib, cells, common, mean }
  })
  const shared = groups.filter(g => g.common.length)
  const mean = (key, port) => geomean(shared.filter(g => !Object.hasOwn(controls, key) || g.lib.bench.restricted)
    .map(g => g.mean(key, port)))
  const sizes = shared.reduce((sum, g) => sum + g.common.length, 0)
  const coverage = shared.length + '/' + groups.length
  const checked = new Map(all.filter(row => row.parity === 'pass').map(row => [row.check, row]))
  const equalCases = [...checked.values()].reduce((total, row) => total + row.equalCases, 0)
  const displayedVersions = versions.length ? versions : unique([...checked.values()].map(row => row.version))
  const name = [engines[engine], displayedVersions.join(', ')].filter(Boolean).join(' ')
  return { engine, name, all, base, variants, groups, sizes, coverage, mean, equalCases }
}

const reports = Object.keys(engines).map(summarizeEngine)
function progress(cells) {
  const completed = cells.filter(row => ['ok', 'disturbed', 'aa-out-of-range'].includes(row.status)).length
  return completed === cells.length ? 'All ' + completed + ' timing cells reached a decision.' :
    '**Partial results.** ' + completed + ' of ' + cells.length + ' timing cells reached a decision. Averages cover only the shared sizes available so far.'
}
const sourceLink = (title, file) => link(title, relative(root, resolve(harnessRoot, file)).replaceAll(' ', '%20'))
const method = [
  'Ratios divide median milliseconds per call. Below 1 means the first arm took less time. JS is the original adapter, bundled JS packages that adapter with Rollup and Terser, and restricted JS implements the narrower Table or Virtual workload.',
  'Each library uses the geometric mean of sizes accepted for **all nine** base ports. Each represented library then has equal weight. Missing sizes stay visible below. Coverage is engine-specific and no engines are pooled.',
  parallel ? '**Concurrent run.** The [schedule](parallel-schedule.json) uses up to seven concurrent sessions across four engines, two warmups and one balanced block per cell. Table and Virtual have six measured rounds, the others four. Short samples and contention increase uncertainty. Avoid ranking close results. Each engine uses the same inputs across ports.' :
    'Each accepted arm ran 3 warmup rounds followed by 12 measured rounds on the same fixed input schedule.',
  'A/A compares two instances of the same artifact. Both port and restricted JS controls must pass where applicable. The CSV records the exact bounds and retry counts.',
  'The ' + sourceLink('protocol', 'README.md') + ' requires AC power and limits estimated outside CPU use to ' + (parallel ? '3 logical cores in addition to the worker group' : '1.3 logical cores') + '. Disturbances and failed duplicate checks allow up to two complete retries. CPU readings use 100% for one logical core. Short-lived work and other WebKit clients can escape attribution.',
  'These comparisons include library design, data structures and host APIs. ' + sourceLink('Elm', 'ELM.md') + ' uses persistent data and a synchronous JavaScript host. Its three React workloads are hybrids with JavaScript components and event handlers.',
].join('\n\n')
const summary = table(['Engine', 'Outputs matched', 'Base timings', 'Import variant timings', 'Common sizes', 'Libraries'],
  reports.map(r => [link(r.name, r.engine + '.md'), r.equalCases, count(r.base), r.variants.length ? count(r.variants) : '—',
    r.sizes + '/' + r.base.length / ports.length, r.coverage]))
const index = [parallel ? '# Concurrent library comparisons' : '# Serial library comparisons', generated + ' · [Per-cell CSV](results.csv) · [Registry](matrix.json)',
  progress(rows), summary, 'Node.js covers seven compute workloads. Each browser also runs three React workloads. Output counts include the separate import variants and exclude Node.js runtime guards for browser-only ports.', method]
const notes = []
if (existsSync(resolve(root, 'FINDINGS.md'))) notes.push('[Findings](FINDINGS.md)')
if (existsSync(resolve(root, 'VERIFICATION.md'))) notes.push('[Workload equivalence checks](VERIFICATION.md)')
if (!parallel && existsSync(resolve(root, 'parallel/RESULTS.md'))) notes.push('[Separate concurrent series](parallel/RESULTS.md)')
if (notes.length) index.splice(2, 0, notes.join(' · '))
for (const metric of ['port/js', 'port/bundled-js', 'port/restricted-js']) {
  if (metric === 'port/restricted-js') index.push('Only Table contributes to the following Node.js column. The browser columns cover Table and Virtual, subject to common-size coverage.')
  index.push('## ' + metric, table(['Port', ...reports.map(r => engines[r.engine])],
    ports.map(id => [label(id), ...reports.map(r => fmt(r.mean(metric, id)))])))
}
index.push('Every engine page links to the check and timing receipts, including excluded results. A dash means there is no qualifying comparison. The separate Rust import experiment never contributes to the nine-port means.')

// A size can be valid within an engine even if another engine rejected a
// duplicate. Also provide fixed membership across engines for direct comparison.
function sameSizes(title, selected) {
  const scope = libraries.filter(lib => selected.every(r => lib.environments.includes(r.engine)))
  const shared = scope.map(lib => {
    const groups = selected.map(r => r.groups.find(g => g.lib.id === lib.id))
    const sizes = lib.bench.cases.filter(id => groups.every(g => g.common.includes(id)))
    return { lib, sizes }
  }).filter(g => g.sizes.length)
  if (!shared.length) return
  const sizeCount = shared.reduce((sum, g) => sum + g.sizes.length, 0)
  const total = scope.reduce((sum, lib) => sum + lib.bench.cases.length, 0)
  const cols = selected.map(r => engines[r.engine])
  const mean = (r, port, metric) => geomean(shared.map(({ lib, sizes }) => geomean(
    r.base.filter(row => row.library === lib.id && row.port === port && sizes.includes(row.case))
      .map(row => row.values[metric]))))
  index.push('## ' + title,
    'Each column uses the same ' + sizeCount + ' of ' + total + ' sizes across ' + shared.length + ' libraries. Each cell shows port/JS followed by port/bundled JS.',
    table(['Port', ...cols], ports.map(port => [label(port), ...selected.map(r =>
      fmt(mean(r, port, 'port/js')) + ' · ' + fmt(mean(r, port, 'port/bundled-js')))])),
    shared.map(({ lib, sizes }) => lib.id + ' (' + sizes.map(id => id.replace('bench-', '')).join(', ') + ')').join(', ') + '.')
}
sameSizes('Matched workloads across four engines', reports)
sameSizes('Matched workloads across three browsers', reports.filter(r => r.engine !== 'node'))

function hostSection(variants) {
  const pairs = variants.filter(row => row.values?.hostVsRust)
  const body = variants.map(row => [row.library, row.case, row.mapStorage, fmt(row.values?.hostVsRust), fmt(row.values?.hostVsRustNormalized)])
  const ids = unique(pairs.map(row => row.library))
  const overall = key => fmt(geomean(ids.map(id => geomean(pairs.filter(row => row.library === id).map(row => row.values[key])))))
  if (pairs.length) body.push(['Equal libraries', pairs.length + '/' + variants.length, '—', overall('hostVsRust'), overall('hostVsRustNormalized')])
  return ['## Rust HashMap import comparison',
    'The variant imports mires::collections::HashMap in place of std::collections::HashMap. ' +
      'The [Chrome probes](map-evidence.json) check active storage on bench-small in both bundles. ' +
      'A ratio requires different observed storage in at least one role and accepted timings for both builds at that size. ' +
      'Matching or unverified storage leaves the ratios blank. The individual timings remain below.',
    'Raw divides variant time by standard Rust time. Normalized divides their port/JS ratios. These are separate timing cells, so the comparison is unpaired.',
    table(['Library', 'Size', 'Chrome storage', 'Raw variant/std', 'Normalized variant/std'], body)]
}

function detail({ lib, cells, common }) {
  const restricted = Boolean(lib.bench.restricted)
  const header = ['Port', 'Size', 'Status', 'P/JS', 'Paired [Q1, Q3]', 'B/JS', 'A/A', 'P/bundled', 'Bundled/JS']
  if (restricted) header.push('P/R', 'R/JS', 'R/bundled', 'R A/A')
  header.push('Evidence')
  const lines = cells.map(row => {
    const v = row.values
    const paired = v ? fmt(v.paired) + ' [' + fmt(v.q1) + ', ' + fmt(v.q3) + ']' : '—'
    const columns = [label(row.port), row.case.replace(/^bench-/, ''), row.status, fmt(v?.['port/js']), paired,
      fmt(v?.['port-b/js']), fmt(v?.['A/A']), fmt(v?.['port/bundled-js']), fmt(v?.['bundled-js/js'])]
    if (restricted) columns.push(...[v?.['port/restricted-js'], v?.['restricted-js/js'], v?.['restricted/bundled-js'], v?.['restricted-A/A']].map(fmt))
    columns.push([link('build', row.build), link('check', row.check), link('samples', row.timing)].filter(Boolean).join(' · ') || '—')
    return columns
  })
  return ['## ' + lib.label, 'Common sizes — ' + (common.map(id => id.replace(/^bench-/, '')).join(', ') || 'none'),
    table(header, lines)]
}

for (const { engine, name, all, base, variants, groups, mean } of reports) {
  const statuses = unique(all.map(row => row.status)).sort()
  const passed = all.filter(ok)
  const ranges = unique(passed.map(row => '[' + row.values.low + ', ' + row.values.high + ']'))
  const page = ['# ' + name, generated + ' · [All engines](RESULTS.md) · [Per-cell CSV](results.csv) · [Registry](matrix.json)',
    progress(all),
    count(base) + ' base timings accepted' + (variants.length ? ' · ' + count(variants) + ' import variant timings accepted' : ''),
    table(['Timing status', 'Cells'], statuses.map(status => [status, all.filter(row => row.status === status).length])),
    method]
  if (ranges.length) {
    const dates = passed.map(row => row.measuredAt).sort()
    page.push('Accepted A/A bounds — ' + ranges.join(', ') + '. ' +
      passed.filter(row => row.retries).length + ' accepted cells needed a retry.',
      'Accepted measurements ran from ' + dates[0] + ' to ' + dates.at(-1) +
      ' (' + unique(passed.map(row => row.mode)).join(', ') + ').')
  }
  for (const key of ['port/js', 'port/bundled-js', 'port/restricted-js']) {
    const relevant = groups.filter(g => key !== 'port/restricted-js' || g.lib.bench.restricted)
    if (!relevant.length) continue
    const body = relevant.map(g => [g.lib.id, g.common.length + '/' + g.lib.bench.cases.length,
      ...ports.map(p => fmt(g.mean(key, p)))])
    body.push(['Equal libraries', relevant.filter(g => g.common.length).length + '/' + relevant.length,
      ...ports.map(p => fmt(mean(key, p)))])
    page.push('## ' + key, table(['Library', 'Sizes', ...ports.map(label)], body))
  }
  const restricted = groups.filter(g => g.lib.bench.restricted)
  if (restricted.length) page.push('## JavaScript controls on common sizes',
    'Each port cell includes its own JavaScript controls. These geometric means give equal weight to the nine cells per common size.',
    table(['Library', 'Restricted/JS', 'Restricted/bundled', 'Bundled/JS'], restricted.map(g =>
      [g.lib.id, ...['restricted-js/js', 'restricted/bundled-js', 'bundled-js/js'].map(key => fmt(g.mean(key)))])))
  if (variants.length) page.push(...hostSection(variants))
  page.push('## Per-size results',
    'P is the first port instance, B its duplicate and R the restricted JavaScript control. Paired shows the median P/JS ratio across rounds and its nearest-rank quartiles. This interval describes observed spread. The sample links include all arms, round order and CPU readings.')
  for (const group of groups) page.push(...detail(group))
  save(engine + '.md', page.join('\n\n'))
}

const fields = ['engine', 'version', 'library', 'case', 'port', 'language', 'parity', 'status', 'common',
  'samples', 'warmups', 'calls', 'portMs', 'jsMs', ...Object.keys(metrics), 'q1', 'paired', 'q3',
  'bundled-js/js', ...Object.keys(controls), 'restricted-js/js', 'mapStorage', 'hostVsRust', 'hostVsRustNormalized',
  'low', 'high', 'retries', 'measuredAt', 'mode', 'workers', 'outsideCpu', 'artifact', 'build', 'guard', 'check', 'timing', 'bundled', 'restricted']
const quote = value => '"' + String(value ?? '').replaceAll('"', '""') + '"'
save('results.csv', [fields.join(','), ...rows.map(row =>
  fields.map(field => quote(row[field] ?? row.values?.[field])).join(','))].join('\r\n'))
save('RESULTS.md', index.join('\n\n'))
console.log(summary)
