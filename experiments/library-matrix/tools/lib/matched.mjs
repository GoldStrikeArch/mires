// Secondary controls for a single documented design choice. Never substitute
// one of these for npm or for the control common to the entire library.
import assert from 'node:assert/strict'
import { mkdirSync, renameSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { commonTerserOptions, rollupBundle, terser } from '../../languages/common.mjs'
import { harnessRoot, receiptsRoot, sha256 } from './registry.mjs'

function replaceOnce(text, from, to) {
  assert.equal(text.split(from).length, 2, 'Review JS control at ' + from)
  return text.replace(from, () => to)
}

function readIdsOnce(text) {
  return replaceOnce(text, `    getValidItems()
      .sort((a, b) => {
        const valueA = a.getAttribute('id')
        const valueB = b.getAttribute('id')
        return (scores.get(valueB) ?? 0) - (scores.get(valueA) ?? 0)
      })
      .forEach((item) => {`, `    const items = getValidItems()
    items.map((item, place) => [place, item.getAttribute('id')])
      .sort((a, b) => (scores.get(b[1]) ?? 0) - (scores.get(a[1]) ?? 0))
      .forEach(([place]) => {
        const item = items[place]`)
}

function activeListeners(text) {
  // No listeners are owned before a successful press or after _endDrag.
  return replaceOnce(text, 'this.mounted = false\n    const node = this.props.nodeRef.current',
    'this.mounted = false\n    if (!this.dragging) return\n    const node = this.props.nodeRef.current')
}

function selectedSnapshots(text) {
  // An immutable scene can retain the selected originals. JS still needs to
  // copy each of those elements so later drag moves cannot mutate the snapshot.
  assert.equal(text.split('originalElements()').length, 3)
  const source = replaceOnce(text, 'const originalElements = () => {', 'const originalElements = (elements) => {')
  return replaceOnce(source, 'for (const element of scene.getNonDeletedElements()) originals.set',
    'for (const element of elements) originals.set').replaceAll('originalElements()', 'originalElements(elements)')
}

// The parent of each control is the library's ordinary restricted JS arm.
export const controls = {
  cmdk: { name: 'js-ids', port: 'elm', module: 'restricted/command.mjs', transform: readIdsOnce },
  'react-grid-layout': { name: 'js-active', port: 'rust', module: 'restricted/draggable-core.mjs', transform: activeListeners },
  excalidraw: { name: 'js-selected', port: 'elm', module: 'editor.mjs', transform: selectedSnapshots },
  zod: { name: 'js-tree', port: 'elm', entry: 'elm-control.mjs' },
}

export async function matchedBundle(library) {
  const spec = controls[library.id]
  const root = resolve(harnessRoot, 'libraries', library.id)
  const entry = spec.entry ? resolve(root, spec.entry) : resolve(harnessRoot, library.bench.restricted)
  let edits = 0
  const plugins = spec.transform ? [{
    name: spec.name,
    transform(code, file) {
      if (file !== resolve(root, spec.module)) return null
      edits++
      return { code: spec.transform(code), map: null }
    },
  }] : []
  const path = await bundledControl(entry, plugins)
  assert.equal(edits, spec.transform ? 1 : 0)
  return path
}

// Apply the ports' packaging to both sides of each JS control comparison.
export async function bundledControl(entry, plugins = []) {
  const bundle = await rollupBundle(entry, { plugins })
  assert.deepEqual(bundle.warnings, [])
  const code = await terser(bundle.code, commonTerserOptions())
  const dir = resolve(receiptsRoot({}), 'references')
  mkdirSync(dir, { recursive: true })
  const path = resolve(dir, sha256(code) + '.mjs')
  const tmp = path + '.' + process.pid + '.tmp'
  writeFileSync(tmp, code)
  renameSync(tmp, path)
  return path
}
