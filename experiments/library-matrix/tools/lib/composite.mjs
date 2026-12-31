// Optional closure for applications composed from other ports. Ordinary ports retain their
// original source inventories, language builders, check receipts and benchmark receipts.
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import {
  fileRecord,
  freshness,
  harnessRoot,
  readJson,
  sourceInventory,
  stableJson,
  walkFiles
} from './registry.mjs'

export const compositeBuilder = resolve(harnessRoot, 'languages/composite/build.mjs')

export function hasComponents(port) {
  const manifest = resolve(port.dir, 'port.json')
  return existsSync(manifest) && Object.hasOwn(readJson(manifest), 'components')
}

export function componentsOf(registry, port) {
  const manifestPath = resolve(port.dir, 'port.json')
  if (!existsSync(manifestPath)) return []
  const names = readJson(manifestPath).components
  if (names === undefined) return []
  if (
    !Array.isArray(names) ||
    !names.length ||
    names.includes(port.library) ||
    new Set(names).size !== names.length
  ) {
    throw new Error(`${port.key}: expected distinct component library names`)
  }
  return names.map((library) => {
    const component = registry.ports.find(
      (p) => p.library === library && p.language === port.language && p.id === port.id
    )
    if (!component)
      throw new Error(`${port.key}: missing same-language component ${library}/${port.id} in registry`)
    if (readJson(resolve(component.dir, 'port.json')).components)
      throw new Error(`${port.key}: expected a standalone component: ${component.key}`)
    return component
  })
}

// Tracked reviewed source manifest (sources + composite linker, independent of local compiler).
export const manifestPath = (port) => resolve(port.dir, 'components.manifest.json')
// Generated per-build lock under the receipts directory (exact local toolchain + linked artifacts).
export const buildLockPath = (paths, port) => resolve(paths.locks, `${port.key}.components.lock.json`)
// Optional frozen snapshot for reproducing a published run when MIRES_FROZEN_COMPONENT_LOCK=1 or --frozen.
export const frozenLockPath = (port) => resolve(port.dir, 'components.frozen.lock.json')
export const lockPath = manifestPath

export function componentSources(registry, port, components) {
  const files = [
    ...walkFiles(resolve(harnessRoot, 'languages/composite')),
    resolve(harnessRoot, 'tools/lib/composite.mjs')
  ]
  const linker = Object.fromEntries(
    files.map((path) => {
      const record = fileRecord(path)
      return [record.path, record.sha256]
    })
  )
  const sources = Object.fromEntries(
    components.map((dep) => [dep.library, sourceInventory(registry, dep).digest])
  )
  return { schema: 2, language: port.language, linker, sources }
}

function describeMismatch(expected, actual, keys) {
  const changed = new Set()
  for (const key of keys) {
    for (const name of new Set([
      ...Object.keys(expected?.[key] ?? {}),
      ...Object.keys(actual?.[key] ?? {})
    ])) {
      if (stableJson(expected?.[key]?.[name]) !== stableJson(actual?.[key]?.[name])) changed.add(name)
    }
  }
  if (stableJson(expected?.linker) !== stableJson(actual?.linker)) changed.add('component linker')
  if (keys.includes('artifacts') && stableJson(expected?.toolchain) !== stableJson(actual?.toolchain)) {
    changed.add('compiler toolchain')
  }
  return [...changed].join(', ') || 'metadata'
}

export function verifyComponentManifest(port, actual) {
  const path = manifestPath(port)
  if (!existsSync(path)) {
    throw new Error(`${port.key}: missing components.manifest.json; refresh with tools/lock-components.mjs`)
  }
  const expected = readJson(path)
  if (stableJson(expected) !== stableJson(actual)) {
    const detail = describeMismatch(expected, actual, ['sources'])
    throw new Error(
      `${port.key}: components.manifest.json mismatch (${detail}); review the changes and run tools/lock-components.mjs`
    )
  }
}

export function verifyBuildLock(paths, port, actual, options = {}) {
  const frozen = options.frozen ?? process.env.MIRES_FROZEN_COMPONENT_LOCK === '1'
  const path = buildLockPath(paths, port)
  if (!existsSync(path)) {
    throw new Error(`${port.key}: missing generated component build lock; rebuild with tools/build.mjs`)
  }
  const expected = readJson(path)
  if (stableJson(expected) !== stableJson(actual)) {
    const detail = describeMismatch(expected, actual, ['sources', 'artifacts'])
    throw new Error(`${port.key}: generated component build lock mismatch (${detail}); rebuild with tools/build.mjs`)
  }
  if (frozen) {
    const frozenPath = frozenLockPath(port)
    if (!existsSync(frozenPath)) {
      throw new Error(`${port.key}: frozen mode requires components.frozen.lock.json; create it with tools/lock-components.mjs --frozen`)
    }
    const frozenExpected = readJson(frozenPath)
    if (stableJson(frozenExpected) !== stableJson(actual)) {
      const detail = describeMismatch(frozenExpected, actual, ['sources', 'artifacts'])
      throw new Error(`${port.key}: components.frozen.lock.json mismatch (${detail})`)
    }
  }
}

export function verifyComponentLock(port, actual) {
  verifyComponentManifest(port, {
    schema: actual.schema,
    language: actual.language,
    linker: actual.linker,
    sources: actual.sources
  })
}

export function compositeFreshness(registry, paths, port, options = {}) {
  const state = freshness(registry, paths, port)
  if (!state.fresh) return state
  try {
    const components = componentsOf(registry, port)
    if (components.length) {
      const sources = componentSources(registry, port, components)
      verifyComponentManifest(port, sources)
      const meta = readJson(resolve(port.dir, 'dist/meta.json'))
      verifyBuildLock(
        paths,
        port,
        {
          ...sources,
          toolchain: meta.toolchain,
          artifacts: meta.componentArtifacts
        },
        options
      )
    }
  } catch (error) {
    return { ...state, fresh: false, status: 'stale', reasons: [error.message] }
  }
  return state
}
