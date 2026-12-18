#!/usr/bin/env node

import { createHash } from 'node:crypto'
import { loadRegistry } from './ports.mjs'
import { existsSync } from 'node:fs'
import { readFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const compareRoot = resolve(here, '..')
const options = parseArgs(process.argv.slice(2))
const staticReport = JSON.parse(await readFile(resolve(compareRoot, options.staticInput), 'utf8'))
const staticById = new Map(staticReport.results.map((row) => [row.id, row]))
const registry = await loadRegistry()
const candidateIds = registry.ports.map(port => port.id)
const filename = options.minified ? 'fp.esm.min.js' : 'fp.esm.js'
const hashes = new Map()
for (const port of [registry.oracle, ...registry.ports]) {
  const artifacts = staticById.get(port.id)?.artifactHashes
  for (const file of Object.keys(staticReport.expected.oracleArtifacts)) {
    const bytes = await readFile(resolve(compareRoot, port.dist, file))
    if (artifacts?.[file] !== createHash('sha256').update(bytes).digest('hex')) {
      throw Error(`Missing or stale static audit for ${port.id}/${file}`)
    }
  }
  hashes.set(port.id, artifacts[filename])
}
const contractHash = async path => createHash('sha256').update(await readFile(path)).digest('hex')
const contracts = new Map([
  [options.baselinePhase, await contractHash(resolve(compareRoot, '../fingerprintjs-rust/tests/browser/contract.js'))],
  [options.extendedPhase, await contractHash(resolve(here, 'feature-parity-contract.js'))],
])
const browsers = ['chrome', 'firefox', 'safari']
const rows = []

for (const id of candidateIds) {
  const staticRow = staticById.get(id)
  if (!staticRow) throw new Error(`static audit is missing ${id}`)
  const baseline = await readPhase(id, options.baselinePhase)
  const extended = await readPhase(id, options.extendedPhase)
  const baselineDifferences = annotateDifferences(baseline)
  const extendedDifferences = annotateDifferences(extended)
  const metadataDifferences = [...baselineDifferences, ...extendedDifferences].filter(difference =>
    isMetadataPath(difference.path))
  const coreDifferences = baselineDifferences.filter(difference => !isMetadataPath(difference.path))
  const behavioralDifferences = extendedDifferences.filter((difference) => !isMetadataPath(difference.path))
  const behavioralIssues = summarizeBehavioralIssues(behavioralDifferences)
  const metadataSummary = summarizeMetadataIssues(staticRow, metadataDifferences)

  const coreFingerprintParity =
    staticRow.sourceRegistryExact === true &&
    staticRow.sourceMetadataDifferences.length === 0 &&
    baseline.length === browsers.length &&
    coreDifferences.length === 0
  const upstreamSideEffectParity = extended.length === browsers.length && behavioralIssues.length === 0
  const observableFunctionMetadata = metadataSummary.differences.length === 0
  const apiKeysAndTypes = staticRow.contractApiExact === true
  const iifeApiShape = staticRow.iifeNamespaceExact === true
  const oracleFormatCoverage = staticRow.packageSurfaceComplete === true
  const strictEsmParity =
    coreFingerprintParity && upstreamSideEffectParity && observableFunctionMetadata && apiKeysAndTypes
  const artifactPackageParity = strictEsmParity && iifeApiShape && oracleFormatCoverage

  rows.push({
    id,
    label: staticRow.label,
    family: staticRow.family,
    baselineMismatch: !staticRow.sourceRegistryExact || staticRow.sourceMetadataDifferences.length > 0 || baselineDifferences.length > 0,
    coreFingerprintParity,
    upstreamSideEffectParity,
    observableFunctionMetadata,
    apiKeysAndTypes,
    iifeApiShape,
    oracleFormatCoverage,
    strictEsmParity,
    artifactPackageParity,
    baselineBrowsers: browserNames(baseline),
    extendedBrowsers: browserNames(extended),
    baselineDifferenceCount: baselineDifferences.length,
    coreDifferences,
    behavioralIssues,
    metadataIssues: metadataSummary.differences,
    metadataSummary: {
      exportedFunctions: metadataSummary.exportedFunctions,
      returnedFunctions: metadataSummary.returnedFunctions,
    },
    behavioralDifferences: uniqueDifferences(behavioralDifferences),
    metadataDifferences: uniqueDifferences(metadataDifferences),
    formatDifferences: staticRow.formatDifferences,
    missingRequiredArtifacts: Object.entries(staticReport.expected.oracleArtifacts)
      .filter(([file, required]) => required && staticRow.artifacts?.[file] !== true)
      .map(([file]) => file),
  })
}

const report = {
  schema: 2,
  filename,
  generatedAt: new Date().toISOString(),
  oracleCommit: staticReport.oracleCommit,
  expected: {
    exportCount: staticReport.expected.exports.length,
    sourceCount: staticReport.expected.sources.length,
    exports: staticReport.expected.exports,
    defaultExports: staticReport.expected.defaultExports,
    sources: staticReport.expected.sources,
    declarationsSha256: staticReport.expected.declarationsSha256,
  },
  definitions: {
    coreFingerprintParity:
      'Exact readable 42-source registry and source metadata, plus zero normalized behavioral differences in the agent, component, custom-source, hash, confidence, and lazy visitor-id differential across Chrome, Firefox, and Safari.',
    upstreamSideEffectParity:
      'Direct utilities, monitoring, debug logging, iframe rejection/cleanup, preparation, and unstable helper behavior match the unmodified FingerprintJS oracle.',
    observableFunctionMetadata:
      'Public Function.name and Function.length, plus audited returned-function metadata, match the oracle.',
    oracleFormatCoverage:
      'All JavaScript formats load and match the oracle namespace, types, default identities, and sample hashes. The TypeScript declaration matches byte for byte.',
  },
  rows,
}

await writeFile(resolve(compareRoot, options.jsonOutput), `${JSON.stringify(report, null, 2)}\n`)
const markdown = renderMarkdown(report)
await writeFile(resolve(compareRoot, options.markdownOutput), markdown)
console.log(markdown)
if (rows.some(row => !row.artifactPackageParity)) process.exitCode = 1

async function readPhase(id, phase) {
  const results = []
  for (const browser of browsers) {
    const path = resolve(compareRoot, 'results', id, phase, `${browser}.json`)
    if (!existsSync(path)) continue
    const cell = JSON.parse(await readFile(path, 'utf8'))
    if (cell.contractHash !== contracts.get(phase) ||
        cell.artifacts?.candidate?.sha256 !== hashes.get(id) ||
        cell.artifacts?.upstream?.sha256 !== hashes.get(registry.oracle.id) ||
        (cell.browser?.browser ?? cell.browser?.name) !== browser ||
        !Array.isArray(cell.comparison?.differences)) {
      throw Error('Stale or malformed comparison at ' + path)
    }
    results.push(cell)
  }
  return results
}

function annotateDifferences(results) {
  return results.flatMap((result) => {
    const browser = result.browser?.browser ?? result.browser?.name ?? 'unknown'
    return (result.comparison?.differences ?? []).map((difference) => ({ ...difference, browser }))
  })
}

function browserNames(results) {
  return results.map((result) => result.browser?.browser ?? result.browser?.name ?? 'unknown')
}

function isMetadataPath(path) {
  return (
    /\.sourceFunctions\.[^.]+\.(?:name|length)$/.test(path) ||
    /\.exportFunctions\.[^.]+\.(?:name|length)$/.test(path) ||
    /\.agent\.get\.(?:name|length)$/.test(path) ||
    /\.unstable\.audio\.(?:name|length)$/.test(path)
  )
}

function summarizeBehavioralIssues(differences) {
  return uniqueDifferences(differences).map(difference => ({
    code: 'behavioral-difference',
    severity: 'behavior',
    browsers: [difference.browser],
    summary: `${difference.path} returned ${shortValue(difference.candidate)}. The oracle returned ${shortValue(difference.upstream)}.`,
  }))
}

function summarizeMetadataIssues(staticRow, runtimeDifferences) {
  const differences = [
    ...(staticRow.exportMetadataDifferences ?? []).map((difference) => ({
      path: `exports.${difference.key}`,
      upstream: difference.expected,
      candidate: difference.actual,
      browser: 'static ESM',
    })),
    ...runtimeDifferences,
  ]
  const unique = uniqueDifferences(differences).map((difference) => ({
    path: difference.path,
    browsers: [difference.browser],
    upstream: difference.upstream,
    candidate: difference.candidate,
  }))
  const exportedFunctions = distinct(unique.flatMap((difference) => {
    const direct = /^exports\.([^.]+)$/.exec(difference.path)
    if (direct) return [direct[1]]
    const runtime = /\.exportFunctions\.([^.]+)\./.exec(difference.path)
    return runtime ? [runtime[1]] : []
  }))
  const returnedFunctions = distinct(unique.flatMap((difference) => {
    const source = /\.sourceFunctions\.([^.]+)\./.exec(difference.path)
    if (source) return ['sources.' + source[1]]
    if (difference.path.includes('.agent.get.')) return ['agent.get']
    if (difference.path.includes('.unstable.audio.')) return ['audio cleanup function']
    return []
  }))
  return { differences: unique, exportedFunctions, returnedFunctions }
}

function uniqueDifferences(differences) {
  const seen = new Map()
  for (const difference of differences) {
    const key = JSON.stringify({
      browser: difference.browser,
      path: difference.path,
      upstream: difference.upstream,
      candidate: difference.candidate,
    })
    if (!seen.has(key)) {
      seen.set(key, {
        browser: difference.browser,
        path: difference.path,
        upstream: difference.upstream,
        candidate: difference.candidate,
      })
    }
  }
  return [...seen.values()]
}

function renderMarkdown(report) {
  const lines = [
    `# FingerprintJS feature parity for \`${report.filename}\``,
    '',
    `Generated ${report.generatedAt}. Oracle commit \`${report.oracleCommit}\`.`,
    '',
    'Incomplete means browser coverage is missing. A failure indicates an observed mismatch.',
    '',
    'Core fingerprinting covers all 42 sources, custom sources, components and hashes across three browsers. Function metadata includes source names and arities. Strict ESM requires both behavior and metadata to match.',
    '',
    '| Implementation | Core fingerprinting | Upstream effects | Function metadata | API keys + `.d.ts` | IIFE shape | Oracle formats | Strict ESM | Artifact package |',
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
  ]
  for (const row of report.rows) {
    const basePending = row.baselineBrowsers.length < browsers.length && !row.baselineMismatch
    const effectsPending = row.extendedBrowsers.length < browsers.length && !row.behavioralIssues.length
    const metaPending = row.extendedBrowsers.length < browsers.length && row.observableFunctionMetadata
    const pending = (basePending || effectsPending) && !row.baselineMismatch &&
      !row.behavioralIssues.length && row.observableFunctionMetadata && row.apiKeysAndTypes
    const cells = [
      row.label, mark(row.coreFingerprintParity, basePending), mark(row.upstreamSideEffectParity, effectsPending),
      mark(row.observableFunctionMetadata, metaPending), mark(row.apiKeysAndTypes), mark(row.iifeApiShape),
      mark(row.oracleFormatCoverage), mark(row.strictEsmParity, pending),
      mark(row.artifactPackageParity, pending && row.iifeApiShape && row.oracleFormatCoverage),
    ]
    lines.push(`| ${cells.join(' | ')} |`)
  }

  if (report.rows.every(row => row.artifactPackageParity)) return lines.join('\n') + '\n'
  if (report.rows.some(row => row.behavioralIssues.length)) {
    lines.push('', '## Upstream behavioral and side-effect gaps', '')
  }
  for (const row of report.rows.filter((entry) => entry.behavioralIssues.length)) {
    lines.push(`### ${row.label}`, '')
    for (const issue of row.behavioralIssues) {
      lines.push(`- **${issue.code}** (${issue.browsers.join(', ')}): ${issue.summary}`)
    }
    lines.push('')
  }

  if (report.rows.some(row => row.metadataIssues.length)) {
    lines.push('', '## Function metadata differences', '')
  }
  for (const row of report.rows.filter((entry) => entry.metadataIssues.length)) {
    const parts = []
    if (row.metadataSummary.exportedFunctions.length) {
      parts.push(`${row.metadataSummary.exportedFunctions.length} exported function(s)`)
    }
    if (row.metadataSummary.returnedFunctions.length) {
      parts.push(`${row.metadataSummary.returnedFunctions.length} source or returned function(s)`)
    }
    const namesOnly = row.metadataIssues.every(issue => issue.path.endsWith('.name'))
    lines.push(`- **${row.label}** has differences in ${namesOnly ? 'names' : 'names or arities'} for ${parts.join(' and ')}.`)
  }

  if (report.rows.some(row => !row.iifeApiShape)) lines.push('', '## IIFE differences', '')
  for (const row of report.rows.filter((entry) => !entry.iifeApiShape)) {
    lines.push(`- **${row.label}** differs in the minified IIFE check.`)
  }

  if (report.rows.some(row => !row.oracleFormatCoverage)) lines.push('', '## Distribution differences', '')
  for (const row of report.rows.filter(entry => entry.formatDifferences?.length)) {
    lines.push(`- **${row.label}** failed the distribution check for ${row.formatDifferences.join(', ')}.`)
  }
  for (const row of report.rows.filter((entry) => entry.missingRequiredArtifacts.length)) {
    lines.push(`- **${row.label}:** ${row.missingRequiredArtifacts.map((file) => `\`${file}\``).join(', ')}.`)
  }
  lines.push('')
  return `${lines.join('\n')}\n`
}

function mark(value, pending = false) {
  if (pending) return 'Incomplete'
  return value ? '**PASS**' : 'FAIL'
}

function distinct(values) {
  return [...new Set(values)]
}

function shortValue(value) {
  const text = JSON.stringify(value)
  return text && text.length > 120 ? `${text.slice(0, 117)}...` : text
}

function parseArgs(args) {
  const minified = args.includes('--minified')
  const suffix = minified ? '-minified' : ''
  const result = {
    minified,
    staticInput: 'results/static.json',
    baselinePhase: 'differential' + suffix,
    extendedPhase: 'feature-parity-extended' + suffix,
    jsonOutput: `results/feature-parity${suffix}.json`,
    markdownOutput: `results/feature-parity${suffix}.md`,
  }
  for (let index = 0; index < args.length; index += 1) {
    const value = args[index]
    if (value === '--minified') continue
    if (value === '--static') result.staticInput = args[++index]
    else if (value === '--baseline-phase') result.baselinePhase = args[++index]
    else if (value === '--extended-phase') result.extendedPhase = args[++index]
    else if (value === '--json') result.jsonOutput = args[++index]
    else if (value === '--markdown') result.markdownOutput = args[++index]
    else throw new Error(`unknown argument: ${value}`)
  }
  return result
}
