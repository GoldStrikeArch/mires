import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import test from 'node:test'
import {
  buildReceiptPath, freshness, harnessRoot, loadRegistry, receiptPaths, repoPath, sourceInventory, writeJson,
} from './lib/registry.mjs'
import { auditEnvironments, suiteOptions, supplementalCheck } from './lib/suites.mjs'

const registry = loadRegistry()

test('every audited benchmark has a verifier and all required browsers are selected', () => {
  const chrome = new Set(suiteOptions('chrome:check', registry).library.split(','))
  const node = new Set(suiteOptions('node:bench', registry).library.split(','))
  for (const library of Object.values(registry.libraries)) {
    assert.equal(node.has(library.id), Boolean(library.bench && library.environments.includes('node')), library.id)
    assert.equal(chrome.has(library.id), !library.environments.includes('node') || Boolean(library.output.async), library.id)
    assert.ok(auditEnvironments(library).includes('node'), library.id)
    if (chrome.has(library.id)) assert.ok(library.environments.includes('chrome'), library.id)
    if (!library.bench) continue
    const port = registry.ports.find(p => p.library === library.id)
    const { verifier } = supplementalCheck(library, port)
    assert.ok(existsSync(verifier), verifier)
    if (verifier.endsWith('check-variants.mjs')) assert.ok(existsSync(library.benchVariantPath), library.id)
  }
  assert.ok(chrome.has('react-pilot'))
  assert.ok(node.has('yjs'))
})

test('React bundles bind the prepared runtime, package lock and workspace bindings', () => {
  for (const port of registry.ports.filter(p => p.library === 'react-flow')) {
    const { files } = sourceInventory(registry, port)
    for (const file of ['package-lock.json', 'tools/prepare-references.mjs',
      'node_modules/react-dom/matrix-entry.mjs', 'node_modules/react-dom/matrix/react.mjs']) {
      assert.ok(files[repoPath(resolve(harnessRoot, file))], port.key + ': ' + file)
    }
    if (port.language === 'rust') {
      for (const crate of ['mires', 'mires-macro', 'ecosystem/mires-react', 'ecosystem/mires-react-macro', 'ecosystem/mires-web']) {
        assert.ok(files[join(crate, 'src/lib.rs')], crate)
      }
    }
  }
})

test('a Rust build cannot be reused when the local compiler differs or is missing', t => {
  const dir = mkdtempSync(join(tmpdir(), 'matrix-receipts-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const paths = receiptPaths(dir)
  const port = { language: 'rust', dir: join(dir, 'port'), key: 'test--rust' }
  const receipt = { built: true, artifacts: [], meta: { toolchain: { backend: 'old', linker: 'old', cli: 'old' } } }
  writeJson(buildReceiptPath(paths, port), { ...receipt, sourceAfter: sourceInventory(registry, port) })
  const state = freshness(registry, paths, port)
  assert.equal(state.fresh, false)
  assert.match(state.reasons.join(', '), /Mires (backend changed|compiler unavailable)/)
})
