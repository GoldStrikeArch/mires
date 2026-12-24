import { resolve } from 'node:path'
import { harnessRoot } from './registry.mjs'

// Async host APIs need a real browser check even if Node has a substitute.
export function auditEnvironments(library) {
  return library.environments.includes('node') && !library.output.async ? ['node'] : ['node', 'chrome']
}

export function suiteOptions(mode, registry) {
  const libraries = Object.values(registry.libraries)
  const select = (environment, filter) => ({
    environments: environment,
    library: libraries.filter(filter).map(library => library.id).join(','),
  })
  switch (mode) {
    case 'node:bench':
      return select('node', library => library.bench && library.environments.includes('node'))
    case 'chrome:check':
      return select('chrome', library => auditEnvironments(library).includes('chrome'))
    default:
      throw Error('Unknown suite: ' + mode)
  }
}

const variantChecks = new Set(['pilot', 'react-pilot', 'minisearch', 'fflate', 'marked', 'earcut'])

export function supplementalCheck(library, port) {
  if (variantChecks.has(library.id) || library.bench.iterations) {
    return { verifier: resolve(harnessRoot, 'tools/check-variants.mjs'), args: [library.id, port.id] }
  }
  return {
    verifier: resolve(harnessRoot, 'libraries', library.id, 'verify.mjs'),
    args: library.environments.includes('node') ? [port.language] : ['chrome', port.language],
  }
}
