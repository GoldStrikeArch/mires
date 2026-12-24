// Materialize two single-variable experiments outside the nine-language base table.
// The copied source tree is hashed by the normal build receipt, including the map choice.
import { cpSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { harnessRoot, readJson, receiptsRoot, writeJson } from './lib/registry.mjs'

const root = receiptsRoot({ receipts: process.argv[2] ?? resolve(harnessRoot, '../../build/library-matrix/controlled') })
const matrix = readJson(resolve(harnessRoot, 'matrix.json'))
const libraries = ['rbush', 'alien-signals', 'd3-force', 'immutable', 'yjs', 'dagre', 'tanstack-table',
  'js-framework', 'tanstack-virtual', 'react-flow']
matrix.libraries = Object.fromEntries(libraries.map(id => [id, matrix.libraries[id]]))
matrix.ports = Object.fromEntries(libraries.map(id => [id, matrix.ports[id]]))
for (const [id, files] of Object.entries({
  'react-flow': ['changes.rs', 'ordered_map.rs', 'stores.rs'],
  'tanstack-virtual': ['measurements.rs'],
})) {
  const dir = resolve(root, 'ports', id, 'rust-host')
  const from = resolve(harnessRoot, 'ports', id, 'rust')
  mkdirSync(dir, { recursive: true })
  const manifest = readJson(resolve(from, 'port.json'))
  manifest.boundary += ' Only the HashMap implementation differs from the standard Rust port.'
  writeJson(resolve(dir, 'port.json'), manifest)
  cpSync(resolve(from, 'src'), resolve(dir, 'src'), { recursive: true })
  for (const file of files) {
    const path = resolve(dir, 'src', file)
    const source = readFileSync(path, 'utf8')
    const old = 'use std::collections::HashMap;'
    if (source.split(old).length !== 2) throw Error('Expected one HashMap import in ' + file)
    writeFileSync(path, source.replace(old, 'use mires::collections::HashMap;'))
  }
  matrix.ports[id].push({ id: 'rust-host', language: 'rust', dir })
}
writeJson(resolve(root, 'matrix.json'), matrix)
