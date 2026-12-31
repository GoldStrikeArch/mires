#!/usr/bin/env node
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { execFileSync } from 'node:child_process'
import { buildReceiptFor } from './build-receipt.mjs'
import { artifactPaths, compareRoot, loadRegistry, parseArgs } from './ports.mjs'

const options = parseArgs()
const registry = await loadRegistry()
const requested = options.ports?.split(',')
const ports = registry.ports.filter(p => requested ? requested.includes(p.id) : p.runtimeDefault)
if (!ports.length || (requested && requested.length !== ports.length)) throw Error('Invalid port selection')
const samples = Number(options.rounds ?? 24)
if (!Number.isSafeInteger(samples) || samples < 6 || samples % 6) throw Error('Use a multiple of six rounds for balanced ordering')
if (options.iterations) throw Error('Batch length is calibrated. Set --min-sample-ms instead.')
const file = p => artifactPaths(resolve(compareRoot, p.dist)).esmMin
const harnessSha256 = createHash('sha256').update(await readFile(new URL(import.meta.url))).digest('hex')
const oracleReceipt = buildReceiptFor(registry.oracle)
const results = []
const lines = ['# FingerprintJS MurmurHash3 kernel', '', 'Median elapsed time relative to the minified TypeScript implementation. Lower is better. Each port runs with its own reference and a replicate.', '',
  '| Port | Kernel | ASCII | Unicode |', '|---|---|---:|---:|']
for (const p of ports) {
  const args = [resolve(compareRoot, 'tools/kernel-worker.mjs'), file(registry.oracle), file(p), p.id, String(samples), String(options['min-sample-ms'] ?? 20)]
  const row = JSON.parse(execFileSync(process.execPath, args, { encoding: 'utf8', timeout: 300000 }))
  const br = buildReceiptFor(p)
  const kernelKind = p.kind === 'rust-hybrid' ? 'js-kernel' : 'compiled'
  row.kernelKind = kernelKind
  row.buildReceipt = { digest: br.digest, sourceDigest: br.sourceInventory.digest, complete: br.complete }
  results.push(row)
  const ratios = Object.values(row.records).map(cell => {
    if (cell.status === 'ok') return cell.comparisons[0].p50.toFixed(3)
    process.exitCode = 1
    return cell.status
  })
  const line = `| ${p.label} | ${kernelKind} | ${ratios.join(' | ')} |`
  console.log(line)
  lines.push(line)
}
const json = resolve(compareRoot, String(options.output || 'results/kernel-matrix.json'))
const md = resolve(compareRoot, String(options.markdown || 'results/kernel-matrix.md'))
await mkdir(dirname(json), { recursive: true })
await mkdir(dirname(md), { recursive: true })
await writeFile(json, JSON.stringify({
  schema: 2,
  generatedAt: new Date().toISOString(),
  node: process.version,
  harnessSha256,
  oracleBuildReceipt: { digest: oracleReceipt.digest, commit: oracleReceipt.oracle?.commit ?? null },
  results,
}, null, 2) + '\n')
await writeFile(md, lines.join('\n') + '\n')
