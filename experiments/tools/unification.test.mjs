import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'

import { loadUnifiedCatalog } from './catalog.mjs'
import { GRADLE_VERSION, defaultGradleBin } from './gradle.mjs'
import { loadWebDriver } from './webdriver.mjs'
import { buildReceiptFor, verifyBuildReceipt, writeBuildReceipt } from '../fingerprintjs-compare/tools/build-receipt.mjs'
import { REQUIRED_ARTIFACTS, loadRegistry } from '../fingerprintjs-compare/tools/ports.mjs'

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
  const rust = registry.ports.find((p) => p.id === 'rust-idiomatic')
  const receipt = buildReceiptFor(rust)
  assert.equal(receipt.suite, 'fingerprintjs')
  assert.equal(receipt.complete, true, JSON.stringify(receipt.missingArtifacts))
  assert.deepEqual(Object.keys(receipt.artifacts).sort(), [...REQUIRED_ARTIFACTS].sort())
  assert.ok(receipt.sourceInventory.fileCount > 10)
  writeBuildReceipt(rust, scratch)
  const verified = verifyBuildReceipt(rust, scratch)
  assert.equal(verified.fresh, true, JSON.stringify(verified.reasons))
})

test('shared Gradle and WebDriver helpers resolve expected paths', () => {
  assert.match(defaultGradleBin(), new RegExp(`gradle-${GRADLE_VERSION}/bin/gradle$`))
  assert.equal(typeof loadWebDriver, 'function')
})
