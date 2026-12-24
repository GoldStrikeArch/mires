#!/usr/bin/env node
// Timing: each port against the JS reference on the library's bench cases, with an A/A noise
// control per port, in Node and in browsers, on the N-arm protocol of tools/lib/protocol.mjs.
//
//   node tools/bench.mjs --library <id,...|all> [--language <id,...|all>]
//     [--environments node,chrome,firefox,safari] [--design triplet|pairs]
//     [--samples 9] [--warmups 2] [--min-sample-ms 20] [--seed 1] [--matrix <registry>] [--receipts <dir>]
//
// Cell designs (README "Timing"):
//   triplet (default)  one cell per port, case and environment with the port (instance
//                      a), the JS reference, and a second, separately imported instance of the
//                      same port artifact (b). port/js = a/js and A/A = a/b come from the same
//                      process or page. Include bundled JS, plus restricted JS twins when defined.
//   pairs              browser-workloads' design: a port-vs-js cell and a separate A/A cell.
// Every cell runs in a fresh Node process (tools/bench-cell.mjs) or a fresh browser page load.
// A port is timed in an environment only when its check receipt there is a pass for the current
// artifact, corpus, reference, normalisation, output form and check protocol (`parity-not-passed`
// otherwise), and its dist/ is its build receipt's output (`stale` otherwise). Inside the cell the
// arms must agree on the canonical checksum and match the environment reference checksum before any
// timing; every call gets a fresh clone of the input, and sampled outputs of every timed run must
// keep the gate checksum (protocol.mjs).
//
// These numbers are not a performance claim; see README "Timing" for what they can and cannot say.

import { verifyToolchains } from './lib/toolchains.mjs'
import { existsSync, readFileSync, mkdirSync, renameSync, writeFileSync } from 'node:fs'
import { randomUUID } from 'node:crypto'
import os from 'node:os'
import { rollup } from 'rollup'
import { minify } from 'terser'
import { resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

import { openBrowser, runWatched, startServer } from './lib/browser.mjs'
import { runNodeCell } from './lib/cells.mjs'
import { digestText, inputText } from './lib/canonical.mjs'
import { controlledRun, parallel } from './lib/quiet.mjs'
import { PROTOCOL_VERSION, cellSeed, mulberry32 } from './lib/protocol.mjs'
import {
  artifactOf, checkReceiptProblem, currentBinding, guardProblem, freshness, harnessIdentity, harnessRoot, integerOption, loadRegistry, majorVersion, numberOption, parseOptions, readJson, sha256,
  receiptPaths, receiptsRoot, repoPath, repositoryRoot, selectPorts, usageError, writeJson,
} from './lib/registry.mjs'

const USAGE = 'usage: node tools/bench.mjs --library <id,...|all> [--language <id,...|all>] [--environments node,chrome,firefox,safari] [--design triplet|pairs] [--samples 24] [--warmups 2] [--min-sample-ms 20] [--seed 1] [--call-timeout 30] [--controlled] [--resume] [--aa-range 0.85,1.18] [--matrix <registry>] [--receipts <dir>]'
const fail = (message) => usageError('bench.mjs', USAGE, message)
const options = parseOptions(process.argv.slice(2), {
  tool: 'bench.mjs', usage: USAGE,
  known: ['library', 'language', 'environments', 'design', 'samples', 'warmups', 'min-sample-ms', 'seed', 'call-timeout', 'aa-range', 'controlled', 'resume', 'matrix', 'receipts'],
})
if (options.library === undefined) fail('--library is required')
// 24 samples: four whole Williams blocks for the triplet (6 orders) and twelve for pairs (2), and
// at least 20, so the reported p95 is not simply the maximum.
const samples = integerOption(options, 'samples', 24, 1, fail)
const callTimeoutMs = numberOption(options, 'call-timeout', 30, fail) * 1000
// A/A p50 outside this range refuses the cell's ratios (`aa-out-of-range`).
const aaRange = options['aa-range'] === undefined ? [0.85, 1.18] : String(options['aa-range']).split(',').map(Number)
if (aaRange.length !== 2 || !aaRange.every((value) => Number.isFinite(value) && value > 0) || aaRange[0] >= aaRange[1]) fail(`--aa-range must be two positive numbers low,high (got ${options['aa-range']})`)
const controlled = options.controlled === true
if (options.controlled !== undefined && !controlled) fail('--controlled is a flag')
const checkHarness = harnessIdentity('check')
const benchHarness = harnessIdentity('bench')
const warmups = integerOption(options, 'warmups', 2, 0, fail)
const minSampleMs = numberOption(options, 'min-sample-ms', 20, fail)
const seed = integerOption(options, 'seed', 1, Number.MIN_SAFE_INTEGER, fail)
const design = options.design ?? 'triplet'
if (parallel && (!controlled || design !== 'triplet' || samples !== 4 || warmups !== 2 ||
    !['node', 'chrome', 'firefox', 'safari'].includes(options.environments))) fail('Use tools/run-parallel.mjs for parallel runs')
if (options.resume !== undefined && (options.resume !== true || !controlled || design !== 'triplet')) fail('--resume requires --controlled and the triplet design')
if (!['triplet', 'pairs'].includes(design)) fail(`--design must be triplet or pairs (got ${design})`)
const registry = loadRegistry(options.matrix && options.matrix !== true ? options.matrix : undefined)
// Libraries without bench cases (the floor library) are not timed.
const skipped = new Set(Object.values(registry.libraries).filter((library) => !library.bench?.cases?.length).map((library) => library.id))
const ports = selectPorts(registry, { library: options.library, language: options.language ?? 'all' }, fail)
  .filter((port) => !skipped.has(port.library))
if (ports.length === 0) fail('the selection names no port of a library with bench cases')
// Block randomize the compiler order without changing the oracle input schedule.
if (controlled) {
  for (const id of new Set(ports.map(port => port.library))) {
    const random = mulberry32(cellSeed(seed, id))
    const positions = ports.flatMap((port, index) => port.library === id ? [index] : [])
    for (let i = positions.length - 1; i > 0; i--) {
      const a = positions[i]
      const b = positions[Math.floor(random() * (i + 1))]
      ;[ports[a], ports[b]] = [ports[b], ports[a]]
    }
  }
}
const requested = options.environments === undefined ? null : String(options.environments).split(',').map((name) => name.trim()).filter(Boolean)
for (const name of requested || []) if (!registry.environments[name]) fail(`unknown environment ${name}`)
if (requested && !requested.length) fail('--environments needs at least one name')
for (const port of ports) for (const env of requested ?? []) {
  if (!registry.libraries[port.library].environments.includes(env)) fail(`${port.library} does not support ${env}`)
}
const paths = receiptPaths(receiptsRoot(options))
const protocolPath = resolve(harnessRoot, 'tools/lib/protocol.mjs')

const DESIGNS = {
  triplet: [{
    cell: 'triplet',
    arms: [
      { key: 'port-a', label: 'A', kind: 'port', instance: 'a' },
      { key: 'js', label: 'J', kind: 'reference' },
      { key: 'port-b', label: 'B', kind: 'port', instance: 'b' },
    ],
    comparisons: [{ name: 'port/js', of: ['port-a', 'js'] }, { name: 'A/A', of: ['port-a', 'port-b'] }, { name: 'port-b/js', of: ['port-b', 'js'] }],
  }],
  pairs: [
    { cell: 'port-vs-js', arms: [{ key: 'port-a', label: 'A', kind: 'port', instance: 'a' }, { key: 'js', label: 'J', kind: 'reference' }], comparisons: [{ name: 'port/js', of: ['port-a', 'js'] }] },
    { cell: 'a-a', arms: [{ key: 'port-a', label: 'A', kind: 'port', instance: 'a' }, { key: 'port-b', label: 'B', kind: 'port', instance: 'b' }], comparisons: [{ name: 'A/A', of: ['port-a', 'port-b'] }] },
  ],
}

const run = {
  runId: randomUUID(),
  schema: 1,
  tool: 'experiments/library-matrix/tools/bench.mjs',
  protocol: {
    version: PROTOCOL_VERSION,
    code: 'experiments/library-matrix/tools/lib/protocol.mjs',
    design,
    baseDesigns: DESIGNS[design].map(({ cell, arms, comparisons }) => ({ cell, arms: arms.map(({ key, kind }) => `${key} (${kind})`), comparisons })),
    controls: design === 'triplet' ? 'Additional bundled reference, plus duplicate restricted JS controls where declared' : null,
    isolation: 'fresh process or document per cell and per case oracle plan',
    gate: 'the port has a current passing check receipt for the environment (same artifact, library binding, check code and environment major version); all arms agree on the canonical checksum, equal to the reference digest that receipt recorded in this environment, before timing; stale dist/ refused',
    aaRange: `A/A p50 outside [${aaRange.join(', ')}] refuses the cell (aa-out-of-range)`,
    inputs: 'every call receives its own structuredClone of the input, made outside the timed region',
    outputs: 'a random pick and the last output of every batch checked once against isolated reference digests',
    calibration: 'registered batch length or isolated JS calibration shared across all arms and ports of a case',
    picks: 'crypto-seeded shared output picks, recorded per workload',
    variants: 'identical per-round variants with independent clones, followed by per-arm disjoint checks',
    watchdog: `a cell with no heartbeat for ${callTimeoutMs / 1000} s is stopped and recorded as hang`,
    order: 'Williams design per block, rows shuffled and labels permuted (mulberry32, seeded per cell)',
    unit: 'p50/p95/min/max are milliseconds per call (sample time / iterationsPerSample)',
    ratio: 'first arm / second arm of per-call p50; paired = median over rounds of the per-round per-call ratio',
  },
  configuration: { controlled, samples, warmups, minSampleMs, seed, design, aaRange, callTimeoutSeconds: callTimeoutMs / 1000,
    ...(parallel ? { workers: parallel, restrictedSamples: 6 } : {}) },
  registry: { path: repoPath(registry.path), sha256: registry.sha256 },
  startedAt: new Date().toISOString(),
  loadAverage: { start: os.loadavg(), end: null },
  host: { platform: process.platform, arch: process.arch, cpu: os.cpus()[0]?.model ?? null, logicalCpus: os.cpus().length },
  libraries: {},
  environments: {},
  cells: [],
}

// Acquire the current library binding and case inputs before opening any browser.
const libraries = {}
for (const id of [...new Set(ports.map((port) => port.library))]) {
  const library = registry.libraries[id]
  const { identity, corpus, binding } = await currentBinding(library)
  if (identity.errors.length) throw new Error(`${id} reference: ${identity.errors.join('; ')}`)
  // The gate's expected checksum is the reference's own output IN THE ENVIRONMENT BEING TIMED,
  // taken from the port's current check receipt there (parityGate): a reference may legitimately
  // produce different output per engine (MiniSearch's BM25 scores go through Math.log, which is not
  // correctly rounded and differs between V8 and SpiderMonkey), and parity is defined per
  // environment. The in-page reference arm must reproduce that digest, and all arms must agree.
  const cases = []
  for (const caseId of library.bench.cases) {
    const item = corpus.cases.find((candidate) => candidate.id === caseId)
    if (!item) throw new Error(`${id}: bench case ${caseId} is not in the corpus`)
    const inputSha256 = await digestText(inputText(item.input))
    cases.push({ id: caseId, note: item.note ?? null, input: item.input, inputSha256 })
  }
  const environments = requested || library.environments
  libraries[id] = { library, identity, cases, environments, binding }
  run.libraries[id] = {
    binding,
    reference: identity,
    corpus: corpus.record,
    output: library.output,
    normalisation: library.normalisation ?? null,
    baseIterations: library.bench.baseIterations ?? 1,
    cases: cases.map(({ id: caseId, note, inputSha256 }) => ({ id: caseId, note, inputSha256 })),
  }
}

const states = new Map(ports.map((port) => [port.key, freshness(registry, paths, port)]))
verifyToolchains(states.values())

function cellConfigs(port, context, item, environment, urlFor, normalisationUrl, variantUrl = null, referenceUrl = null, expected = null) {
  return DESIGNS[design].map((spec) => ({
    library: port.library,
    port: port.id,
    case: item.id,
    design: spec.cell,
    arms: spec.arms.map((arm) => ({ key: arm.key, label: arm.label, kind: arm.kind, url: urlFor(arm) })),
    comparisons: spec.comparisons,
    input: item.input,
    expectedInputSha256: item.inputSha256,
    expectedChecksum: expected?.digest ?? null,
    expectedChecksumSource: expected?.source ?? null,
    aaRange,
    output: context.library.output,
    normalisationUrl,
    variantUrl,
    referenceUrl,
    warmups,
    samples: parallel && context.library.bench.restricted ? 6 : samples,
    minSampleMs,
    baseIterations: context.library.bench.baseIterations ?? 1,
    fixedIterations: context.library.bench.iterations?.[item.id],
    seed: cellSeed(seed, environment, port.library, port.id, item.id, spec.cell),
  }))
}

function nodeCell(config) {
  return runNodeCell(resolve(harnessRoot, 'tools/bench-cell.mjs'), config, { cwd: harnessRoot, callTimeoutMs })
}

// Timing is only for ports whose parity holds: the port's check receipt for this environment must
// be a pass for the current artifact, under the current library binding and check protocol.
function parityGate(port, environmentKey, environmentMajor) {
  const path = resolve(paths.checks, `${port.key}--${environmentKey}.json`)
  const cell = existsSync(path) ? readJson(path) : null
  const artifact = artifactOf(states.get(port.key).receipt)
  const nodePath = resolve(paths.checks, `${port.key}--node.json`)
  const problem = checkReceiptProblem(cell, { artifact, binding: libraries[port.library].binding, harness: checkHarness, environmentMajor })
    ?? guardProblem(existsSync(nodePath) ? readJson(nodePath) : null, { artifact, binding: libraries[port.library].binding, harness: checkHarness })
  const receipt = cell ? { path: repoPath(path), sha256: sha256(readFileSync(path)), status: cell.status, checkedAt: cell.checkedAt ?? null, checkProtocol: cell.checkProtocol ?? null, environment: cell.environmentIdentity?.label ?? null } : null
  if (problem) return { refusal: { status: 'parity-not-passed', reason: `${problem.status}: ${problem.reason}`, parity: problem }, receipt, expected: {} }
  // This environment's reference digest for every bench case, from the same receipt.
  const expected = {}
  for (const item of libraries[port.library].cases) {
    const recorded = cell.cases?.find((candidate) => candidate.id === item.id)?.referenceDigest
    if (!recorded) {
      const reason = `the check receipt records no reference digest for bench case ${item.id}`
      return { refusal: { status: 'parity-not-passed', reason, parity: { status: 'not-checked', reason } }, receipt, expected: {} }
    }
    expected[item.id] = { digest: recorded, source: `reference digest of case ${item.id} in ${receipt.path} (${receipt.environment ?? environmentKey})` }
  }
  return { refusal: null, receipt, expected }
}

function record(port, environmentKey, environment, config, result, loadAverage, refused = null, gate = null) {
  const state = states.get(port.key)
  const artifact = artifactOf(state.receipt)
  const cell = {
    schema: 1,
    runId: run.runId,
    benchProtocol: PROTOCOL_VERSION,
    harness: benchHarness,
    node: process.version,
    binding: libraries[port.library].binding,
    checkReceipt: gate?.receipt ?? null,
    library: port.library,
    port: port.id,
    language: port.language,
    environment: environmentKey,
    environmentIdentity: environment,
    case: config?.case ?? null,
    design: config?.design ?? null,
    measuredAt: new Date().toISOString(),
    status: refused ? refused.status : result.status,
    reason: refused ? refused.reason : (result.error?.message ?? (result.mismatch ? `output-mismatch in ${result.mismatch.arm} ${result.mismatch.phase} ${result.mismatch.round} (${result.mismatch.output})` : null)),
    parity: refused?.parity ?? null,
    artifact,
    loadAverage,
    result: refused ? null : result,
  }
  const name = `${port.key}--${environmentKey}--${cell.case ?? 'all'}--${cell.design ?? design}.json`
  const file = resolve(paths.bench, port.library, name)
  // A refusal during resume (e.g. the browser is unavailable) cannot
  // invalidate a completed sample. Retain the failure in the run summary.
  if (options.resume && refused && existsSync(file)) {
    run.cells.push({ ...cell, receipt: null })
  } else {
    const temp = file + '.' + run.runId + '.tmp'
    writeJson(temp, cell)
    renameSync(temp, file)
    run.cells.push({ ...cell, receipt: repoPath(file) })
  }
  // A cell that is not `ok` (aa-out-of-range included) has no ratio to show.
  const ratio = (label) => (cell.status === 'ok' ? result?.comparisons?.find((comparison) => comparison.name === label) : null)
  const parts = [`${environmentKey}: ${port.key} ${cell.case ?? ''} ${cell.design ?? ''} ${cell.status}`]
  if (design !== 'pairs' && ratio('port/js')) parts.push(`port/js p50 ${ratio('port/js').p50.toFixed(3)}`)
  if (ratio('port/bundled-js')) parts.push(`port/bundled-js ${ratio('port/bundled-js').p50.toFixed(3)}`)
  if (ratio('port/restricted-js')) parts.push(`port/restricted-js ${ratio('port/restricted-js').p50.toFixed(3)}`)
  if (ratio('A/A')) parts.push(`A/A ${ratio('A/A').p50.toFixed(3)}`)
  if (cell.status === 'aa-out-of-range') parts.push(`(${result.aaOutOfRange.name} p50 ${result.aaOutOfRange.p50.toFixed(3)} outside [${result.aaOutOfRange.range.join(', ')}]; no ratio)`)
  else if (cell.reason && cell.status !== 'ok') parts.push(`(${String(cell.reason).split('\n')[0].slice(0, 200)})`)
  process.stdout.write(`${parts.join('  ')}\n`)
}

function refusedCells(port, environmentKey, environment, refusal, gate = null) {
  const context = libraries[port.library]
  for (const item of context.cases) for (const spec of DESIGNS[design]) {
    record(port, environmentKey, environment, { case: item.id, design: spec.cell }, null, null, refusal, gate)
  }
}

// Keep the source adapter as the oracle. A second, equally packaged JS arm shows
// whether comparing a bundled port with the npm module graph changed the result.
const packaged = new Map()
async function packagedReference(library, restricted = false) {
  const entry = restricted ? resolve(harnessRoot, library.bench.restricted) : library.referencePath
  if (packaged.has(entry)) return packaged.get(entry)
  const bundle = await rollup({ input: entry, onwarn(warning) {
    if (!['CIRCULAR_DEPENDENCY', 'THIS_IS_UNDEFINED'].includes(warning.code)) throw Error(warning.message)
  } })
  try {
    const { output } = await bundle.generate({ format: 'es', exports: 'named' })
    if (output.length !== 1 || output[0].imports.length) throw Error('Expected one standalone reference module')
    const { code } = await minify(output[0].code, { module: true, safari10: true, format: { comments: false } })
    if (!code) throw Error('Empty reference bundle')
    const digest = sha256(code)
    const dir = resolve(paths.root, 'references')
    mkdirSync(dir, { recursive: true })
    const file = resolve(dir, digest + '.mjs')
    const temp = file + '.' + run.runId + '.tmp'
    writeFileSync(temp, code)
    renameSync(temp, file)
    const arm = { key: 'bundled', kind: 'control', label: 'M', url: pathToFileURL(file).href, sha256: digest, sourceSha256: sha256(readFileSync(entry)) }
    packaged.set(entry, arm)
    return arm
  } finally {
    await bundle.close()
  }
}

// Cache only verification plans. Every timed cell runs in a fresh realm. Both
// JS controls get the same Rollup and Terser settings as the size measurement.
const plans = new Map()
async function controls(config, library, url) {
  if (config.design !== 'triplet') return
  const arm = await packagedReference(library)
  config.arms.push({ ...arm, url: url(arm) })
  config.comparisons = [...config.comparisons, { name: 'port/bundled-js', of: ['port-a', 'bundled'] }]
  if (library.bench.restricted) {
    const control = await packagedReference(library, true)
    const entry = url(control)
    const suffix = entry.includes('?') ? '&' : '?'
    config.arms.push(
      { ...control, key: 'restricted', label: 'R', url: entry + suffix + 'instance=a' },
      { ...control, key: 'restricted-b', label: 'S', url: entry + suffix + 'instance=b' })
    config.comparisons.push({ name: 'port/restricted-js', of: ['port-a', 'restricted'] },
      { name: 'restricted-A/A', of: ['restricted', 'restricted-b'] },
      { name: 'restricted/bundled-js', of: ['restricted', 'bundled'] })
  }
}

// An interrupted series is restartable without rerolling the noise gate.
// A completed rejection counts as an attempt. Stale inputs always invalidate it.
function resumed(port, config, engine, identity, gate) {
  if (!options.resume) return false
  const file = resolve(paths.bench, port.library, `${port.key}--${engine}--${config.case}--triplet.json`)
  if (!existsSync(file)) return false
  let previous
  try { previous = readJson(file) } catch (error) {
    if (error instanceof SyntaxError) return false
    throw error
  }
  const r = previous.result
  if (!r || !['ok', 'aa-out-of-range', 'disturbed'].includes(previous.status) ||
      previous.library !== port.library || previous.port !== port.id || previous.case !== config.case ||
      previous.environment !== engine || previous.environmentIdentity?.version !== identity.version ||
      previous.environmentIdentity?.driver !== identity.driver || previous.harness?.sha256 !== benchHarness.sha256 ||
      previous.binding?.digest !== libraries[port.library].binding.digest ||
      previous.artifact?.sha256 !== artifactOf(states.get(port.key).receipt).sha256 ||
      previous.checkReceipt?.sha256 !== gate.receipt.sha256 || r.status !== previous.status ||
      !r.control || !r.samplesBalanced || !r.matchedInputs || !r.deterministic ||
      (r.control.parallel?.workers ?? 0) !== parallel ||
      r.seed !== config.seed || r.samples !== config.samples || r.warmups !== warmups || r.minSampleMs !== minSampleMs ||
      r.aaRange?.join() !== config.aaRange.join() || r.arms?.length !== config.arms.length ||
      r.arms.some((a, i) => a.key !== config.arms[i].key || a.sha256 !== config.arms[i].sha256 ||
        a.sourceSha256 !== config.arms[i].sourceSha256 || a.iterationsPerSample !== config.fixedIterations)) return false
  run.cells.push({ ...previous, receipt: repoPath(file) })
  console.log('Resumed', port.key, engine, config.case, previous.status)
  return true
}

async function execute(config, engine, invoke) {
  const key = JSON.stringify([engine, config.library, config.case, config.expectedChecksum, config.arms.length])
  if (!plans.has(key)) {
    const prepared = await invoke({ ...config, prepare: true, challengeCount: config.arms.length })
    if (prepared.result.status !== 'ok') return prepared
    if (!prepared.result.plan) throw Error('No oracle plan received')
    plans.set(key, prepared.result.plan)
  }
  config.plan = plans.get(key)
  const attempts = []
  for (;;) {
    const ready = engine === 'safari' ? () => invoke({ ...config, readiness: true }) : null
    const reply = controlled ? await controlledRun(engine, () => invoke(config), ready) : await invoke(config)
    const { result } = reply
    if (!controlled || reply.sessionLost || !['aa-out-of-range', 'disturbed'].includes(result.status) || attempts.length === 2) {
      if (attempts.length) result.previousAttempts = attempts
      return reply
    }
    attempts.push(result)
    console.log('Repeating complete cell', engine, config.library, config.port, config.case, result.status)
  }
}

const nodeIdentity = { name: 'node', version: process.version, label: `node ${process.version}`, v8: process.versions.v8, isolation: 'fresh node process per cell' }
if (ports.some((port) => libraries[port.library].environments.includes('node'))) {
  run.environments.node = { status: 'ok', environment: nodeIdentity }
  for (const port of ports) {
    const context = libraries[port.library]
    if (!context.environments.includes('node')) continue
    const state = states.get(port.key)
    if (!state.fresh) {
      refusedCells(port, 'node', nodeIdentity, { status: state.status, reason: state.reasons.join('; ') })
      continue
    }
    const gate = parityGate(port, 'node', majorVersion(nodeIdentity))
    if (gate.refusal) {
      refusedCells(port, 'node', nodeIdentity, gate.refusal, gate)
      continue
    }
    const artifactUrl = pathToFileURL(resolve(port.dir, 'dist/index.min.js')).href
    const referenceUrl = pathToFileURL(context.library.referencePath).href
    for (const item of context.cases) {
      const normalisationUrl = context.library.normalisationPath ? pathToFileURL(context.library.normalisationPath).href : null
      const variantUrl = context.library.benchVariantPath ? pathToFileURL(context.library.benchVariantPath).href : null
      for (const config of cellConfigs(port, context, item, 'node', (arm) => (arm.kind === 'port' ? `${artifactUrl}?instance=${arm.instance}` : referenceUrl), normalisationUrl, variantUrl, referenceUrl, gate.expected[item.id])) {
        await controls(config, context.library, arm => arm.url)
        if (resumed(port, config, 'node', nodeIdentity, gate)) continue
        const loadStart = os.loadavg()
        const { result } = await execute(config, 'node', async request => ({ result: await nodeCell(request) }))
        record(port, 'node', nodeIdentity, config, result, { start: loadStart, end: os.loadavg() }, null, gate)
      }
    }
  }
}

// Browsers.
const browsers = [...new Set(ports.flatMap((port) => libraries[port.library].environments))].filter((name) => registry.environments[name].kind === 'browser')
if (browsers.length) {
  const files = new Set([protocolPath, resolve(harnessRoot, 'tools/lib/canonical.mjs')])
  for (const context of Object.values(libraries)) {
    for (const module of [...context.identity.modules, ...context.identity.normalisationModules, ...context.identity.benchVariantModules]) files.add(resolve(repositoryRoot, module.path))
  }
  if (design === 'triplet') for (const { library } of Object.values(libraries)) {
    if (!library.environments.some(name => browsers.includes(name))) continue
    files.add(fileURLToPath((await packagedReference(library)).url))
    if (library.bench.restricted) files.add(fileURLToPath((await packagedReference(library, true)).url))
  }
  for (const port of ports) files.add(resolve(port.dir, 'dist/index.min.js'))
  const server = await startServer([...files])
  let load = 0
  try {
    for (const browser of browsers) {
      const targets = ports.filter((port) => libraries[port.library].environments.includes(browser))
      let session = await openBrowser(registry.environments[browser].webdriver, { server, scriptTimeoutMs: 1_800_000 })
      if (session.error) {
        run.environments[browser] = { status: 'unavailable', reason: session.error }
        process.stdout.write(`${browser}: timing unavailable: ${session.error.split('\n')[0]}\n`)
        for (const port of targets) refusedCells(port, browser, null, { status: 'unavailable', reason: session.error })
        continue
      }
      run.environments[browser] = { status: 'ok', environment: { ...session.environment, isolation: 'fresh page load per cell' } }
      process.stdout.write(`${browser}: timing in ${session.environment.label}\n`)
      try {
        for (const port of targets) {
          const state = states.get(port.key)
          if (!state.fresh) {
            refusedCells(port, browser, run.environments[browser].environment, { status: state.status, reason: state.reasons.join('; ') })
            continue
          }
          if (session.error) {
            refusedCells(port, browser, run.environments[browser].environment, { status: 'unavailable', reason: `the session could not be reopened after a hang: ${session.error}` })
            continue
          }
          const gate = parityGate(port, browser, majorVersion(session.environment))
          if (gate.refusal) {
            refusedCells(port, browser, run.environments[browser].environment, gate.refusal, gate)
            continue
          }
          const context = libraries[port.library]
          for (const item of context.cases) {
            for (const spec of DESIGNS[design]) {
              if (session.error) {
                record(port, browser, run.environments[browser].environment, { case: item.id, design: spec.cell }, null, null, { status: 'unavailable', reason: `the session could not be reopened after a hang: ${session.error}` }, gate)
                continue
              }
              const [config] = cellConfigs(port, context, item, browser,
                arm => arm.kind === 'port' ? resolve(port.dir, 'dist/index.min.js') : context.library.referencePath,
                context.library.normalisationPath, context.library.benchVariantPath, context.library.referencePath,
                gate.expected[item.id]).filter(candidate => candidate.design === spec.cell)
              await controls(config, context.library, arm => fileURLToPath(arm.url))
              if (resumed(port, config, browser, session.environment, gate)) continue
              const loadStart = os.loadavg()
              const { result, sessionLost } = await execute(config, browser, async request => {
                load++
                const query = `?load=${load}`
                const url = path => path && server.url(path, query)
                const payload = {
                  ...request, referenceUrl: url(request.referenceUrl), normalisationUrl: url(request.normalisationUrl),
                  variantUrl: url(request.variantUrl),
                  arms: request.arms.map(arm => {
                    const [path, suffix] = arm.url.split('?')
                    const extra = arm.kind === 'port' ? 'instance=' + arm.key : suffix
                    return { ...arm, url: url(path) + (extra ? '&' + extra : '') }
                  }),
                }
                const reply = await runWatched(session, server, load, url(protocolPath),
                  request.readiness ? 'checkVisibility' : request.prepare ? 'prepareCell' : 'runCell', payload, { callTimeoutMs })
                if (reply.result?.cspViolations?.length) {
                  reply.result.status = 'runtime-guard'
                  reply.result.error = { message: 'CSP refused ' + JSON.stringify(reply.result.cspViolations) }
                  delete reply.result.comparisons
                }
                return reply
              })
              record(port, browser, run.environments[browser].environment, config, result, { start: loadStart, end: os.loadavg() }, null, gate)
              if (sessionLost) session = await openBrowser(registry.environments[browser].webdriver, { server, scriptTimeoutMs: 1_800_000 })
            }
          }
        }
      } finally {
        await session.driver?.quit().catch(() => {})
      }
    }
  } finally {
    await server.close()
  }
}

run.loadAverage.end = os.loadavg()
run.finishedAt = new Date().toISOString()

// Rows: one per port, environment and case, with port/js and A/A side by side.
run.rows = []
for (const port of ports) {
  for (const environment of libraries[port.library].environments) {
    for (const item of libraries[port.library].cases) {
      const cells = run.cells.filter((cell) => cell.port === port.id && cell.library === port.library && cell.environment === environment && cell.case === item.id)
      if (!cells.length) continue
      const qualified = cells.length === DESIGNS[design].length && cells.every(cell => cell.status === 'ok')
      if (!qualified) {
        for (const cell of cells) {
          if (cell.result) delete cell.result.comparisons
        }
      }
      const comparison = (name) => cells.map((cell) => cell.result?.comparisons?.find((candidate) => candidate.name === name)).find(Boolean) ?? null
      const arm = (key) => cells.map((cell) => cell.result?.arms?.find((candidate) => candidate.key === key)).find(Boolean) ?? null
      run.rows.push({
        library: port.library,
        port: port.id,
        language: port.language,
        environment,
        case: item.id,
        status: qualified ? 'ok' : cells.find(cell => cell.status !== 'ok')?.status ?? 'incomplete',
        artifactSha256: cells[0].artifact?.sha256 ?? null,
        portP50: arm('port-a')?.perCallMs?.p50 ?? null,
        portP95: arm('port-a')?.perCallMs?.p95 ?? null,
        jsP50: arm('js')?.perCallMs?.p50 ?? null,
        jsP95: arm('js')?.perCallMs?.p95 ?? null,
        bundledP50: comparison('port/bundled-js')?.p50 ?? null,
        restrictedP50: comparison('port/restricted-js')?.p50 ?? null,
        ratioP50: comparison('port/js')?.p50 ?? null,
        ratioP95: comparison('port/js')?.p95 ?? null,
        p95IsMax: comparison('port/js')?.p95IsMax ?? null,
        portBRatioP50: comparison('port-b/js')?.p50 ?? null,
        pairedP50: comparison('port/js')?.paired?.p50 ?? null,
        aaP50: comparison('A/A')?.p50 ?? null,
        aaPairedP50: comparison('A/A')?.paired?.p50 ?? null,
        iterationsPerSample: { port: arm('port-a')?.iterationsPerSample ?? null, js: arm('js')?.iterationsPerSample ?? null },
        coldImportMs: { port: arm('port-a')?.coldImportMs ?? null, js: arm('js')?.coldImportMs ?? null },
        loadAverage: cells.map((cell) => cell.loadAverage).filter(Boolean),
      })
    }
  }
}
for (const id of Object.keys(libraries)) {
  writeJson(resolve(paths.bench, parallel ? `${id}.${options.environments}.summary.json` : `${id}.summary.json`), {
    ...run,
    libraries: { [id]: run.libraries[id] },
    cells: run.cells.filter((cell) => cell.library === id).map(({ result, ...cell }) => ({ ...cell, comparisons: result?.comparisons ?? null })),
    rows: run.rows.filter((row) => row.library === id),
  })
}

const number = (value, digits = 3) => (typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '-')
const header = ['environment', 'port', 'case', 'port p50', 'js p50', 'port/js', 'paired', 'A/A', 'status']
const lines = [header, ...run.rows.map((row) => [row.environment, row.port, row.case, number(row.portP50, 4), number(row.jsP50, 4),
  number(row.ratioP50, 2), number(row.pairedP50, 2), number(row.aaP50, 3), row.status])]
const widths = header.map((_, column) => Math.max(...lines.map((line) => String(line[column]).length)))
process.stdout.write(`\ntiming (ms per call; port/js = p50/p50; paired = median per-round ratio; A/A = port-a/port-b p50)\n`)
for (const line of lines) process.stdout.write(`${line.map((value, column) => String(value).padEnd(widths[column])).join('  ').trimEnd()}\n`)
for (const [name, environment] of Object.entries(run.environments)) if (environment.status !== 'ok') process.stdout.write(`${name}: ${environment.status} (${environment.reason.split('\n')[0]})\n`)
process.stdout.write(`load average start ${run.loadAverage.start.map((value) => value.toFixed(2)).join(' ')}, end ${run.loadAverage.end.map((value) => value.toFixed(2)).join(' ')}\n`)
process.stdout.write('These numbers are not a performance claim: read every ratio next to its A/A and the load average.\n')
const bad = run.rows.filter(row => row.status !== 'ok' && (requested || row.status !== 'unavailable'))
process.exitCode = bad.length ? 1 : 0
