import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'

import { loadUnifiedCatalog } from './catalog.mjs'
import { GRADLE_VERSION, defaultGradleBin } from './gradle.mjs'
import { loadWebDriver } from './webdriver.mjs'
import { buildReceiptFor, sourceInventoryForPort, verifyBuildReceipt, writeBuildReceipt } from '../fingerprintjs-compare/tools/build-receipt.mjs'
import { REQUIRED_ARTIFACTS, artifactPaths, loadRegistry } from '../fingerprintjs-compare/tools/ports.mjs'

test('unified catalog registers matrix and FingerprintJS in-place with distinct ranking groups', () => {
  const catalog = loadUnifiedCatalog()
  assert.equal(catalog.schema, 1)
  assert.equal(catalog.suites['library-matrix'].libraries.length, 37)
  assert.equal(catalog.suites['fingerprintjs-package'].ports.length, 16)
  assert.equal(catalog.suites['fingerprintjs-package'].requiredArtifacts.length, 8)
  const melange = catalog.suites['fingerprintjs-kernel'].ports.find((p) => p.id === 'melange')
  const hybrid = catalog.suites['fingerprintjs-kernel'].ports.find((p) => p.id === 'rust-hybrid')
  assert.equal(melange.kernelKind, 'compiled')
  assert.equal(hybrid.kernelKind, 'js-kernel')
  // Every suite keeps its own ranking group instead of collapsing into one score.
  const groups = Object.values(catalog.suites).map((s) => s.rankingGroup)
  assert.equal(new Set(groups).size, groups.length)
})

test('FingerprintJS build receipts require all 8 contract artifacts and detect staleness', async (t) => {
  const registry = await loadRegistry()
  const scratch = mkdtempSync(join(tmpdir(), 'mires-fp-receipt-'))
  t.after(() => rmSync(scratch, { recursive: true, force: true }))
  assert.equal(REQUIRED_ARTIFACTS.length, 8)

  // Real registry source inventory works on a fresh checkout without built dist/ files.
  const rust = registry.ports.find((p) => p.id === 'rust-idiomatic')
  assert.ok(sourceInventoryForPort(rust).fileCount > 10)

  // Synthetic port fixture verifies all 8 required artifacts, missing-artifact rejection,
  // and source-change staleness independently of local build artifacts.
  const portDir = join(scratch, 'port')
  const distDir = join(portDir, 'dist')
  const receiptsDir = join(scratch, 'receipts')
  mkdirSync(join(portDir, 'src'), { recursive: true })
  mkdirSync(distDir, { recursive: true })
  const srcFile = join(portDir, 'src', 'lib.rs')
  writeFileSync(srcFile, 'pub fn version() -> u32 { 1 }\n')
  const paths = artifactPaths(distDir)
  for (const name of REQUIRED_ARTIFACTS) writeFileSync(paths[name], `// ${name}\n`)

  const port = { id: 'synth-port', label: 'Synthetic', family: 'rust', kind: 'rust', dir: portDir, dist: distDir }
  const receipt = buildReceiptFor(port)
  assert.equal(receipt.suite, 'fingerprintjs')
  assert.equal(receipt.complete, true, JSON.stringify(receipt.missingArtifacts))
  assert.deepEqual(Object.keys(receipt.artifacts).sort(), [...REQUIRED_ARTIFACTS].sort())
  writeBuildReceipt(port, receiptsDir)
  assert.equal(verifyBuildReceipt(port, receiptsDir).fresh, true)

  // Deleting any required artifact marks the receipt incomplete and stale.
  rmSync(paths.types)
  const missing = verifyBuildReceipt(port, receiptsDir)
  assert.equal(missing.fresh, false)
  assert.equal(missing.receipt.complete, false)
  assert.deepEqual(missing.receipt.missingArtifacts, ['types'])

  // Restoring the artifact and mutating an authored source marks the receipt stale.
  writeFileSync(paths.types, '// types\n')
  writeFileSync(srcFile, 'pub fn version() -> u32 { 2 }\n')
  const mutated = verifyBuildReceipt(port, receiptsDir)
  assert.equal(mutated.fresh, false)
  assert.match(mutated.reasons.join('; '), /authored sources changed/)
})

test('shared Gradle and WebDriver helpers resolve expected paths', () => {
  assert.match(defaultGradleBin(), new RegExp(`gradle-${GRADLE_VERSION}/bin/gradle$`))
  assert.equal(typeof loadWebDriver, 'function')
})
