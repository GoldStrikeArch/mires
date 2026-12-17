#!/usr/bin/env node

import { comparisonConditions, validatePairs, phases } from './observations.mjs'
import { existsSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'

import { sha256 } from '../../fingerprintjs-rust/tools/common.mjs'
import { compareRoot, loadRegistry, parseArgs } from './ports.mjs'

const options = parseArgs()
const registry = await loadRegistry()
const matrixPath = resolve(compareRoot, String(options.matrix || 'results/matrix.json'))
const matrix = JSON.parse(await readFile(matrixPath, 'utf8'))
const matrixById = new Map(matrix.implementations.map((impl) => [impl.id, impl]))
const resultRoot = resolve(compareRoot, String(options.results || 'results'))
const requested = options.ports
  ? new Set(String(options.ports).split(',').map((value) => value.trim()).filter(Boolean))
  : null
const ports = registry.ports.filter((port) => requested ? requested.has(port.id) : port.runtimeDefault)

if (!ports.length || (requested && ports.length !== requested.size)) throw Error('Invalid port selection')
const metricSpecs = phases.map(name => [name, record => record.metrics[name]])

let conditions
const implementations = []
for (const port of ports) {
  const benchDir = resolve(resultRoot, port.id, 'bench')
  const cells = []
  const receipts = []
  let smoke = false
  if (existsSync(benchDir)) {
    const { runId, browsers } = JSON.parse(await readFile(resolve(benchDir, 'selection.json'), 'utf8'))
    for (const requestedBrowser of browsers) {
      const file = requestedBrowser + '.json'
      const data = JSON.parse(await readFile(resolve(benchDir, file), 'utf8'))
      if (data.runId !== runId || data.browser?.name?.toLowerCase() !== requestedBrowser) {
        throw Error('Incomplete browser timing run for ' + port.id + '/' + requestedBrowser)
      }
      if (data.port !== port.id || !data.minified || !Number.isSafeInteger(data.runs)) throw Error('Invalid production receipt: '+file)
      for (const [key, artifact] of [['candidate', port], ['upstream', registry.oracle]]) {
        const hash = sha256(await readFile(resolve(compareRoot, artifact.dist, 'fp.esm.min.js')))
        if (data.artifacts?.[key]?.sha256 !== hash || matrixById.get(artifact.id)?.artifacts?.esmMin?.sha256 !== hash) throw Error('Stale timing receipt for '+port.id)
      }
      validatePairs(data)
      receipts.push(data)
      smoke ||= data.runs < 20
      const browser = data.browser.name
      for (const scenario of data.scenarios || ['idle']) {
        const candidate = data.records.filter((record) => record.implementation === 'boundary' && record.scenario === scenario)
        const oracle = data.records.filter((record) => record.implementation === 'upstream' && record.scenario === scenario)
        if (candidate.length !== data.runs || oracle.length !== data.runs) throw Error('Incomplete pairs for '+port.id)
        const metrics = {}
        for (const [name, read] of metricSpecs) {
          const left = candidate.map(read).filter(finite)
          const right = oracle.map(read).filter(finite)
          if (!left.length || !right.length) continue
          const p50 = percentile(left, 0.50)
          const p95 = percentile(left, 0.95)
          const oracleP50 = percentile(right, 0.50)
          const oracleP95 = percentile(right, 0.95)
          metrics[name] = {
            p50,
            p95,
            oracleP50,
            oracleP95,
            p50Ratio: oracleP50 > 0 ? p50 / oracleP50 : null,
            p95Ratio: oracleP95 > 0 ? p95 / oracleP95 : null,
          }
        }
        const ratios = candidate.map((row, i) => row.metrics.total / oracle[i].metrics.total)
        cells.push({ browser, version: data.browser.version, scenario, runs: data.runs, metrics,
          pairedTotal: { median: percentile(ratios, 0.5), q1: percentile(ratios, 0.25), q3: percentile(ratios, 0.75) },
        })
      }
    }
  }

  if (!cells.length) throw Error('Missing runtime observations for ' + port.id)
  const current = comparisonConditions(receipts)
  conditions ??= current
  if (JSON.stringify(conditions) !== JSON.stringify(current)) throw Error('Different browser timing conditions for ' + port.id)
  const aggregate = {}
  for (const [name] of metricSpecs) {
    aggregate[name] = {
      p50Ratio: geometricMean(cells.map((cell) => cell.metrics[name]?.p50Ratio).filter(positive)),
      p95Ratio: geometricMean(cells.map((cell) => cell.metrics[name]?.p95Ratio).filter(positive)),
    }
  }
  const totalCellRatios = cells.map((cell) => cell.metrics.total?.p95Ratio).filter(positive)
  const maxTotalP95Ratio = totalCellRatios.length ? Math.max(...totalCellRatios) : null
  const primaryRuntimeRatio = smoke ? null : aggregate.total.p95Ratio
  const runtimeGate = primaryRuntimeRatio == null || maxTotalP95Ratio == null
    ? 'missing'
    : primaryRuntimeRatio <= 1.05 && maxTotalP95Ratio <= 1.05
      ? 'pass'
      : primaryRuntimeRatio <= 1.10 && maxTotalP95Ratio <= 1.10
        ? 'watch'
        : 'fail'
  const size = matrixById.get(port.id)?.artifacts?.esmMin || null
  const oracleSize = matrixById.get('oracle')?.artifacts?.esmMin || null
  if (smoke) throw Error('Fewer than 20 observations for '+port.id+'. Smoke runs cannot be ranked.')
  implementations.push({
    id: port.id,
    label: port.label,
    profile: port.profile,
    cells: cells.length,
    primaryRuntimeRatio,
    maxTotalP95Ratio,
    runtimeGate,
    aggregate,
    size: size ? {
      bytes: size.bytes,
      gzip9: size.gzip9,
      brotli11: size.brotli11,
      gzipRatio: oracleSize?.gzip9 ? size.gzip9 / oracleSize.gzip9 : null,
    } : null,
    details: cells,
  })
}

const output = {
  schema: 2,
  generatedAt: new Date().toISOString(),
  conditions,
  methodology: {
    primary: 'geometric mean of candidate/oracle total p95 across available browser/scenario cells',
    gate: 'pass requires aggregate and every measured total p95 cell to stay within 5% of the oracle; watch is within 10%',
    pairedTotal: 'within-pair ratios of total elapsed time, reported separately per browser and scenario',
    candidateSlot: 'boundary',
    oracleSlot: 'upstream',
  },
  implementations,
}
const jsonPath = resolve(compareRoot, String(options.output || 'results/runtime-matrix.json'))
await mkdir(dirname(jsonPath), { recursive: true })
await writeFile(jsonPath, `${JSON.stringify(output, null, 2)}\n`)

const markdown = renderMarkdown(output)
const markdownPath = resolve(compareRoot, String(options.markdown || 'results/runtime-matrix.md'))
await mkdir(dirname(markdownPath), { recursive: true })
await writeFile(markdownPath, markdown)
process.stdout.write(markdown)

function renderMarkdown(data) {
  const lines = [
    '# FingerprintJS production runtime matrix',
    '',
    `Generated ${data.generatedAt}.`,
    '',
    'Each row compares a minified ESM bundle with its own upstream control. Elapsed time starts after transfer and ends after reading the visitor ID. The interval is the middle half of the within-pair ratios. Lower is faster.',
    '',
    '| Implementation | Browser | Scenario | Pairs | Port median ms | JS median ms | Paired median | Q1–Q3 | p95 ratio | ESM gzip-9 |',
    '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
  ]
  for (const impl of data.implementations) {
    for (const cell of impl.details) {
      const { total } = cell.metrics
      const { median, q1, q3 } = cell.pairedTotal
      lines.push([
        `| ${impl.label}`, cell.browser + ' ' + cell.version, cell.scenario, cell.runs,
        total.p50.toFixed(2), total.oracleP50.toFixed(2), ratio(median),
        ratio(q1) + '–' + ratio(q3), ratio(total.p95Ratio), impl.size.gzip9, '',
      ].join(' | '))
    }
  }
  lines.push('')
  return `${lines.join('\n')}\n`
}

function percentile(values, q) {
  const sorted = [...values].sort((a, b) => a - b)
  if (sorted.length === 1) return sorted[0]
  const index = (sorted.length - 1) * q
  const lower = Math.floor(index)
  const upper = Math.ceil(index)
  const weight = index - lower
  return sorted[lower] * (1 - weight) + sorted[upper] * weight
}

function geometricMean(values) {
  if (!values.length) return null
  return Math.exp(values.reduce((sum, value) => sum + Math.log(value), 0) / values.length)
}

function finite(value) {
  return Number.isFinite(value)
}

function positive(value) {
  return Number.isFinite(value) && value > 0
}

function ratio(value) {
  return Number.isFinite(value) ? `${value.toFixed(2)}×` : '—'
}
