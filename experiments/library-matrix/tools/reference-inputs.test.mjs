import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import test from 'node:test'
import { currentBinding, harnessRoot, loadRegistry, moduleGraph } from './lib/registry.mjs'

const registry = loadRegistry()

test('the generated Acorn corpus matches the pinned sources, options and case order', async () => {
  const { corpus } = await currentBinding(registry.libraries.acorn)
  assert.equal(corpus.record.sha256, '41d7e2d5d5f7007cf21d3a69805cb19bad6c726b7912a5dc15568b6d2dcfd560')
})

test('the application workloads have complete port sets, prepared references and distinct timed cases', async () => {
  for (const id of ['acorn', 'cmdk', 'excalidraw', 'preact', 'prosemirror', 'react-grid-layout', 'xterm', 'zod']) {
    const library = registry.libraries[id]
    const ports = registry.ports.filter(port => port.library === id)
    assert.deepEqual(ports.map(p => p.language).sort(), Object.keys(registry.languages).sort(), id)
    for (const port of ports) assert(existsSync(resolve(port.dir, 'port.json')), port.key)

    const { corpus, identity } = await currentBinding(library)
    assert.deepEqual(identity.errors, [], id)
    const control = resolve(harnessRoot, library.bench.restricted)
    assert.notEqual(control, library.referencePath, id)
    assert.deepEqual((await moduleGraph(control)).errors, [], id)
    const cases = new Set(corpus.cases.map(c => c.id))
    const timed = library.bench.cases
    assert.equal(new Set(timed).size, timed.length, id)
    for (const name of timed) {
      assert(cases.has(name), id + '/' + name)
      assert(library.bench.iterations[name] > 0, id + '/' + name)
    }
  }
})
