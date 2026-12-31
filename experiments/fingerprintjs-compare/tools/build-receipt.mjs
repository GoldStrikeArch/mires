#!/usr/bin/env node
// Immutable FingerprintJS build receipts aligned with library-matrix receipt conventions.
// Binds authored port sources, lockfiles, packaging/harness scripts, frozen oracle metadata,
// and all 8 required distribution files into build/fingerprintjs/builds/<port>.json.

import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { dirname, extname, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { REQUIRED_ARTIFACTS, artifactPaths, compareRoot, loadRegistry, parseArgs, rustRoot } from './ports.mjs'

export const repoRoot = resolve(compareRoot, '../..')
export const receiptsRoot = resolve(repoRoot, 'build/fingerprintjs')
export const buildsDir = resolve(receiptsRoot, 'builds')

const SKIP_DIRS = new Set(['node_modules', 'dist', '_build', 'build', 'target', 'elm-stuff', 'kotlin-emit'])
const SKIP_FILES = new Set(['compiled.js', 'elm.js', 'elm.raw.js', '.static-agent-entry.mjs'])
const SOURCE_EXTS = new Set([
  '.rs', '.res', '.resi', '.ml', '.mli', '.elm', '.scala', '.kt', '.dart', '.ts',
  '.js', '.mjs', '.cjs', '.json', '.sbt', '.kts', '.toml', '.yaml', '.yml', '.go', '.properties', '.txt',
])
const NAMED_FILES = new Set(['dune', 'dune-project', 'pubspec.lock', 'go.mod', 'go.sum', 'gradle.properties', 'LICENSE'])

const sha256 = (data) => createHash('sha256').update(data).digest('hex')
const repoRel = (path) => relative(repoRoot, path).replaceAll('\\', '/')

function stableJson(value) {
  return `${JSON.stringify(value, null, 2)}\n`
}

export function sourceInventoryForPort(port) {
  const portDir = resolve(compareRoot, port.dir)
  const files = {}
  const walk = (dir) => {
    if (!existsSync(dir)) return
    for (const entry of readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.name.startsWith('.')) continue
      const full = resolve(dir, entry.name)
      if (entry.isDirectory()) {
        if (SKIP_DIRS.has(entry.name)) continue
        if (port.family === 'rescript' && entry.name === 'lib') continue
        walk(full)
      } else if (entry.isFile()) {
        if (SKIP_FILES.has(entry.name) || entry.name.endsWith('.res.mjs')) continue
        if (!SOURCE_EXTS.has(extname(entry.name)) && !NAMED_FILES.has(entry.name)) continue
        files[repoRel(full)] = sha256(readFileSync(full))
      }
    }
  }
  walk(portDir)
  for (const shared of [
    'package.json',
    'package-lock.json',
    'experiments/fingerprintjs-compare/ports.json',
    'experiments/fingerprintjs-rust/oracle/frozen.json',
    'experiments/tools/package-fingerprint.mjs',
    'experiments/tools/build-fingerprint-rust.mjs',
    'experiments/tools/rust-wrappers.mjs',
    'experiments/tools/gradle.mjs',
    'experiments/tools/webdriver.mjs',
  ]) {
    const full = resolve(repoRoot, shared)
    if (existsSync(full)) files[shared] = sha256(readFileSync(full))
  }
  const ordered = Object.fromEntries(Object.keys(files).sort().map((k) => [k, files[k]]))
  return {
    digest: sha256(JSON.stringify(ordered)),
    fileCount: Object.keys(ordered).length,
    files: ordered,
  }
}

export function buildReceiptPath(portId, dir = buildsDir) {
  return resolve(dir, `${portId}.json`)
}

export function buildReceiptFor(port) {
  const dist = resolve(compareRoot, port.dist)
  const paths = artifactPaths(dist)
  const present = Object.fromEntries(Object.entries(paths).map(([k, p]) => [k, existsSync(p)]))
  const artifacts = {}
  for (const name of REQUIRED_ARTIFACTS) {
    if (!present[name]) continue
    const bytes = readFileSync(paths[name])
    artifacts[name] = { path: repoRel(paths[name]), bytes: bytes.length, sha256: sha256(bytes) }
  }
  const missing = REQUIRED_ARTIFACTS.filter((name) => !present[name])
  const complete = missing.length === 0
  const frozenPath = resolve(rustRoot, 'oracle/frozen.json')
  const frozen = existsSync(frozenPath) ? JSON.parse(readFileSync(frozenPath, 'utf8')) : null
  const variant = present.variant ? JSON.parse(readFileSync(paths.variant, 'utf8')) : null
  const attribution = present.attribution ? JSON.parse(readFileSync(paths.attribution, 'utf8')) : null
  const sourceInventory = sourceInventoryForPort(port)
  const core = {
    schema: 1,
    suite: 'fingerprintjs',
    port: port.id,
    label: port.label,
    family: port.family || port.kind,
    kind: port.kind,
    profile: port.profile || variant?.profile || 'unspecified',
    runtimeDefault: Boolean(port.runtimeDefault),
    dir: repoRel(resolve(compareRoot, port.dir)),
    dist: repoRel(dist),
    built: complete,
    complete,
    missingArtifacts: missing,
    oracle: frozen ? { commit: frozen.oracle?.commit ?? null, version: frozen.oracle?.version ?? null, frozenSha256: sha256(readFileSync(frozenPath)) } : null,
    sourceInventory,
    artifacts,
    variant,
    attribution,
  }
  return {
    ...core,
    digest: sha256(JSON.stringify(core)),
  }
}

export function writeBuildReceipt(port, dir = buildsDir) {
  const receipt = buildReceiptFor(port)
  const path = buildReceiptPath(port.id, dir)
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, stableJson(receipt))
  return { path, receipt }
}

export function verifyBuildReceipt(port, dir = buildsDir) {
  const path = buildReceiptPath(port.id, dir)
  if (!existsSync(path)) {
    return { fresh: false, status: 'missing', reasons: [`missing build receipt ${repoRel(path)}`] }
  }
  const saved = JSON.parse(readFileSync(path, 'utf8'))
  const current = buildReceiptFor(port)
  const reasons = []
  if (!current.complete) reasons.push(`missing required artifacts: ${current.missingArtifacts.join(', ')}`)
  if (saved.sourceInventory?.digest !== current.sourceInventory.digest) reasons.push('authored sources changed since build receipt')
  for (const name of REQUIRED_ARTIFACTS) {
    if (saved.artifacts?.[name]?.sha256 !== current.artifacts?.[name]?.sha256) {
      reasons.push(`artifact ${name} digest differs from build receipt`)
    }
  }
  if (saved.digest !== current.digest && !reasons.length) reasons.push('build receipt metadata changed')
  return {
    fresh: reasons.length === 0,
    status: reasons.length === 0 ? 'fresh' : 'stale',
    reasons,
    receipt: current,
    path,
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const options = parseArgs()
  const registry = await loadRegistry()
  const all = [registry.oracle, ...registry.ports]
  const selected = options.port ? all.filter((p) => p.id === options.port) : all
  if (!selected.length) throw Error(`Unknown port: ${options.port}`)
  const verifyOnly = options.verify === true
  let failures = 0
  for (const port of selected) {
    if (verifyOnly) {
      const state = verifyBuildReceipt(port)
      console.log(`${port.id}: ${state.status}${state.reasons.length ? ` (${state.reasons.join('; ')})` : ''}`)
      if (!state.fresh) failures++
    } else {
      const { receipt } = writeBuildReceipt(port)
      console.log(`${port.id}: ${receipt.complete ? 'complete' : 'incomplete'} ${receipt.digest.slice(0, 12)} (${receipt.sourceInventory.fileCount} inputs)`)
      if (!receipt.complete) failures++
    }
  }
  if (failures) process.exitCode = 1
}
